cmake_minimum_required(VERSION 3.18)
project(funi LANGUAGES CXX)

# Standalone CMake builds also use the version declared in pyproject.toml.
set(metadata_file "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${metadata_file}")
file(STRINGS "${metadata_file}" version_line REGEX "^version *= *\"")
if(NOT version_line MATCHES "^version *= *\"([^\"]+)\"$")
  message(FATAL_ERROR "Cannot read the project version from pyproject.toml")
endif()
set(funi_version "${CMAKE_MATCH_1}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimized by default (-O3 -DNDEBUG / /O2 /DNDEBUG via CMake's Release flags)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(funi NB_STATIC NOMINSIZE src/module.cpp)
target_compile_definitions(funi PRIVATE FUNI_VERSION="${funi_version}")
target_include_directories(funi PRIVATE src)

install(TARGETS funi LIBRARY DESTINATION .)
