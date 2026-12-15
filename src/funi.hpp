#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace funi {

using Index = std::int64_t;

/// Raw storage that is *not* zero-initialized (unlike std::vector), for
/// trivial types only.
template<typename T>
using Storage = std::unique_ptr<T[]>;

template<typename T>
Storage<T> Allocate(const std::size_t n) {
  return Storage<T>(new T[n]); // default-init: no zeroing for trivial T
}

/// Result of `UniqueRows`.
struct Unique {
  Index n_rows{};
  Index n_unique{};
  Storage<Index> ids;     ///< [n_unique] row of the input of each unique row
  Storage<Index> inverse; ///< [n_rows] unique row number of each input row
};

// Small coordinate runs are scanned directly. For a crowded run,
// these median splits bound each lookup in the original coordinate space.
struct KeyedRow {
  double key;
  Index row;
};

constexpr Index leaf_size = 16;

template<typename T>
void SplitRows(KeyedRow* rows,
               Index count,
               const T* data,
               Index cols,
               Index axis) {
  if (count <= leaf_size) {
    return;
  }
  const Index mid = count / 2;
  std::nth_element(rows, rows + mid, rows + count, [&](auto a, auto b) {
    return data[a.row * cols + axis] < data[b.row * cols + axis];
  });
  rows[mid].key = data[rows[mid].row * cols + axis];
  const Index next = (axis + 1 == cols) ? 0 : axis + 1;
  SplitRows(rows, mid, data, cols, next);
  SplitRows(rows + mid + 1, count - mid - 1, data, cols, next);
}

template<typename T, typename Claim>
void VisitNeighbors(const KeyedRow* rows,
                    Index count,
                    const T* point,
                    Index cols,
                    Index axis,
                    double radius,
                    const Claim& claim) {
  if (count <= leaf_size) {
    for (Index i{}; i < count; ++i) {
      claim(rows[i].row);
    }
    return;
  }
  const Index mid = count / 2;
  const double delta = static_cast<double>(point[axis]) - rows[mid].key;
  const Index next = (axis + 1 == cols) ? 0 : axis + 1;
  if (std::abs(delta) <= radius) {
    claim(rows[mid].row);
  }
  if (delta <= radius) {
    VisitNeighbors(rows, mid, point, cols, next, radius, claim);
  }
  if (delta >= -radius) {
    VisitNeighbors(rows + mid + 1,
                   count - mid - 1,
                   point,
                   cols,
                   next,
                   radius,
                   claim);
  }
}

/// Greedy Euclidean-radius groups. The first unassigned input row becomes
/// the representative and claims every unassigned neighbor within tolerance.
template<typename T>
Unique UniqueRows(const T* data,
                  const Index n_rows,
                  const Index n_cols,
                  const double tolerance) {
  if (!std::isfinite(tolerance) || tolerance < 0) {
    throw std::invalid_argument("tolerance must be finite and nonnegative");
  }
  Unique out;
  out.n_rows = n_rows;
  out.inverse = Allocate<Index>(n_rows);
  Index* const inverse = out.inverse.get();
  std::fill_n(inverse, n_rows, Index{-1});

  if (n_rows == 0) {
    out.ids = Allocate<Index>(0);
    return out;
  }
  if (n_cols == 0) { // zero-width rows are all equal
    std::fill_n(inverse, n_rows, Index{0});
    out.n_unique = 1;
    out.ids = Allocate<Index>(1);
    out.ids[0] = 0;
    return out;
  }

  auto keyed = Allocate<KeyedRow>(n_rows);
  for (Index r{}; r < n_rows; ++r) {
    for (Index c{}; c < n_cols; ++c) {
      if (!std::isfinite(data[r * n_cols + c])) {
        throw std::invalid_argument("query coordinates must be finite");
      }
    }
    keyed[r].row = r;
  }

  // Keep the common distance check free of square roots and divisions.
  // Only extreme radii need rescaling. Power-of-two scaling is exact
  // whenever its result is representable.
  const bool scale =
      tolerance > 0
      && (tolerance < std::sqrt(std::numeric_limits<double>::min())
          || tolerance >= std::sqrt(std::numeric_limits<double>::max()));
  const int exponent = scale ? std::ilogb(tolerance) : 0;
  const double radius = scale ? std::scalbn(tolerance, -exponent) : tolerance;
  const double radius2 = radius * radius;
  auto close = [&](Index a, Index b) {
    const T* lhs = data + a * n_cols;
    const T* rhs = data + b * n_cols;
    if (tolerance == 0) {
      return std::equal(lhs, lhs + n_cols, rhs);
    }
    double sum{};
    for (Index c{}; c < n_cols; ++c) {
      double d = static_cast<double>(lhs[c]) - static_cast<double>(rhs[c]);
      if (scale) {
        d = std::scalbn(d, -exponent);
      }
      sum += d * d;
    }
    return sum <= radius2;
  };

  std::vector<Index> visit_order;
  auto group_run = [&](KeyedRow* rows, Index count) {
    // Exact duplicates and isolated tight clusters usually finish here.
    const Index first =
        std::min_element(rows, rows + count, [](auto a, auto b) {
          return a.row < b.row;
        })->row;
    ++out.n_unique;
    Index remaining{};
    for (Index i{}; i < count; ++i) {
      const Index row = rows[i].row;
      if (row == first || close(first, row)) {
        inverse[row] = first;
      } else {
        rows[remaining++] = rows[i];
      }
    }
    if (remaining == 0) {
      return;
    }
    visit_order.clear();
    for (Index i{}; i < remaining; ++i) {
      visit_order.push_back(rows[i].row);
    }
    std::sort(visit_order.begin(), visit_order.end());
    SplitRows(rows, remaining, data, n_cols, 0);
    for (Index r : visit_order) {
      if (inverse[r] != -1) {
        continue;
      }
      ++out.n_unique;
      inverse[r] = r;
      VisitNeighbors(rows,
                     remaining,
                     data + r * n_cols,
                     n_cols,
                     0,
                     tolerance,
                     [&](Index row) {
                       if (inverse[row] == -1 && close(r, row)) {
                         inverse[row] = r;
                       }
                     });
    }
  };

  // A gap larger than the radius on any one axis separates independent
  // problems. Try the next axis only when the run has at least halved,
  // so constant coordinates and high dimensions cannot cause deep recursion.
  auto partition =
      [&](auto&& self, KeyedRow* rows, Index count, Index axis) -> void {
    while (axis + 1 < n_cols
           && std::all_of(rows + 1, rows + count, [&](const KeyedRow& row) {
                return data[row.row * n_cols + axis]
                       == data[rows[0].row * n_cols + axis];
              })) {
      ++axis;
    }
    for (Index i{}; i < count; ++i) {
      rows[i].key = data[rows[i].row * n_cols + axis];
    }
    std::sort(rows, rows + count, [](auto a, auto b) { return a.key < b.key; });
    for (Index begin{}; begin < count;) {
      Index end = begin + 1;
      while (end < count && rows[end].key - rows[end - 1].key <= tolerance) {
        ++end;
      }
      const Index size = end - begin;
      if (size > leaf_size && size <= count / 2 && axis + 1 < n_cols) {
        self(self, rows + begin, size, axis + 1);
      } else {
        group_run(rows + begin, size);
      }
      begin = end;
    }
  };
  partition(partition, keyed.get(), n_rows, 0);

  // Each representative precedes its members, so one pass turns original
  // row numbers into compact group labels in input order.
  out.ids = Allocate<Index>(out.n_unique);
  Index next{};
  for (Index r{}; r < n_rows; ++r) {
    if (inverse[r] == r) {
      out.ids[next] = r;
      inverse[r] = next++;
    } else {
      inverse[r] = inverse[inverse[r]];
    }
  }
  return out;
}

} // namespace funi
