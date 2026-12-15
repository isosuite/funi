# funi
Find UNIque float array rows.
[numpy.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html) with `axis=0`, but for float arrays and with a tolerance.

Rows are visited in input order. The first unassigned row becomes a representative
and claims all remaining rows within the given Euclidean tolerance. If a row is
within range of two representatives, the earlier one wins. For example, with
one-dimensional rows `[0, 1, 2]` and tolerance `1`, the representatives are
`[0, 2]` and the inverse is `[0, 0, 1]`.

Inputs must be finite float64 or float32 coordinates and a finite, nonnegative
tolerance. Zero tolerance groups coordinate-wise equal rows. A gap larger than the tolerance on any coordinate separates
independent groups. The search handles isolated duplicates directly and uses a
k-d tree for crowded groups of candidates. Distance checks use float64
arithmetic for both input types. The returned rows retain their input dtype.

## Install
```bash
pip install funi
```

## Quick Start
```python
import funi
import numpy as np

print(funi.__version__)

arr = np.random.random((10000, 3))
arr = np.vstack((arr, arr, arr))
np.random.shuffle(arr)

unique_data, unique_ids, inverse = funi.unique_rows(arr, tolerance=1e-11)

assert np.allclose(unique_data, arr[unique_ids])  # unique rows of the original array
assert np.allclose(arr, unique_data[inverse])     # map back to the original array
assert np.all(np.diff(unique_ids) > 0)            # first occurrences, in order of appearance
```


`unique_ids` are the first occurrence of each group; unique rows keep their order of appearance (`[1 2 3 3 5 2 4]` -> `[1 2 3 5 4]`).
