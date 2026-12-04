---
title: "Installation"
description: "How to build the mpdsp extension module and install it in development mode"
---

`mp-dsp-python` is the Python integration layer for the
[mixed-precision DSP](https://github.com/stillwater-sc/mp-dsp) C++ library,
providing nanobind bindings, matplotlib visualizations, and Jupyter notebooks
for the full DSP domain. The C++ library does the mixed-precision math; Python
orchestrates experiments and presents results, all from a single
`import mpdsp` statement.

## Dependencies

| Library | Purpose | Repository |
|---------|---------|------------|
| [mp-dsp](https://github.com/stillwater-sc/mp-dsp) | C++ DSP algorithms | `stillwater-sc/mp-dsp` |
| [Universal](https://github.com/stillwater-sc/universal) | Number type arithmetic (posit, cfloat, fixpnt, ...) | `stillwater-sc/universal` |
| [MTL5](https://github.com/stillwater-sc/mtl5) | Dense/sparse linear algebra | `stillwater-sc/mtl5` |
| [nanobind](https://github.com/wjakob/nanobind) | C++ ↔ Python bindings | `wjakob/nanobind` |
| [NumPy](https://numpy.org/) | Array interop (all data passes through NumPy) | — |
| [matplotlib](https://matplotlib.org/) | 2D visualization | — |
| [Streamlit](https://streamlit.io/) | Interactive dashboard (optional) | — |

## Build

Prerequisites: Python 3.9+, CMake 3.22+, and a C++20 compiler.

```bash
git clone https://github.com/stillwater-sc/mp-dsp-python.git
cd mp-dsp-python
pip install nanobind numpy matplotlib

# Build the C++ extension module
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Install in development mode
pip install -e .
```

The build system resolves `mp-dsp`, Universal, and MTL5 in this order:

1. **Sibling clone** — if a checkout exists at `../mp-dsp`, `../universal`, or
   `../mtl5`, it is used directly. This is the recommended workflow when
   iterating across the C++ stack and the Python bindings together.
2. **`find_package`** — MTL5 only; checks for an installed package config.
3. **`FetchContent`** — pulled from GitHub at the pin tags below. Used by
   `cibuildwheel` and any other environment without local siblings.

Minimum versions enforced at configure time on the sibling-clone path (stale
checkouts abort with a clear error and the `git checkout` command needed to
fix them):

| Peer | Floor (sibling-path) | FetchContent pin |
|---|---|---|
| `mp-dsp` | ≥ 0.10.0 | `v0.10.0` |
| `universal` | ≥ 5.2.0 | `v5.2.0` |
| `mtl5` | ≥ 5.22.0 | `v5.22.0` |

Only the DSP pin is constrained to lag the floor during a development cycle:
it moves in lockstep with `project(VERSION)` and only advances at release
time. Override at configure time with `-DMPDSP_REQUIRED_DSP_VERSION=...`
(lower the floor for experimentation) or `-DMPDSP_DSP_PIN=main` (build against
an unreleased upstream).

The optional extras in `pyproject.toml` pull in the plotting, notebook and
dashboard dependencies: `plot`, `notebook`, `dashboard`, `dev`, and `all`.

## Next steps

The [Quick Start](/mp-dsp-python/getting-started/quick-start/) introduces the `dtype` dispatch and walks through the Python API.
