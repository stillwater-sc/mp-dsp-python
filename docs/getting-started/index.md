# Getting started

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

## Mixed-precision type dispatch

The mixed-precision entry points (filters, spectral primitives, image
processing, quantization, conditioning, estimation) accept a `dtype` parameter
selecting the arithmetic configuration. Helpers outside a mixed-precision
datapath, such as the signal generators and `add_noise`, do not; the
[API reference](../api_reference.md) gives each function's signature. Python
never sees C++ template types — it passes a string key and gets back
`float64` NumPy arrays.

```python
# Same API, different arithmetic — IIR/FIR filters
result_f32  = filt.process(signal, dtype="gpu_baseline")    # float state+sample
result_p16  = filt.process(signal, dtype="posit_full")      # posit<32,2> / posit<16,1>
result_half = filt.process(signal, dtype="half")            # cfloat<16,5> throughout

# Image processing
edges_ref = mpdsp.canny(img, 0.1, 0.3, dtype="reference")
edges_p8  = mpdsp.canny(img, 0.1, 0.3, dtype="tiny_posit")

# Quantization
quantized = mpdsp.adc(signal, dtype="half")

# Estimation
kf = mpdsp.KalmanFilter(2, 1, dtype="cf24")
```

### Pre-instantiated configurations

| Config | CoeffScalar | StateScalar | SampleScalar | Target |
|--------|-------------|-------------|--------------|--------|
| `reference` | double | double | double | Ground truth |
| `gpu_baseline` | double | float | float | GPU / embedded CPU |
| `ml_hw` | double | float | cfloat<16,5> (IEEE half) | ML accelerator |
| `posit_full` | double | posit<32,2> | posit<16,1> | Mixed-precision posit pipeline |
| `cf24` | double | cfloat<24,5> | cfloat<24,5> | Custom 24-bit float research |
| `half` | double | cfloat<16,5> | cfloat<16,5> | IEEE half throughout |
| `sensor_8bit` | double | double | integer<8> | Standard 8-bit sensor ADC |
| `sensor_6bit` | double | double | integer<6> | Noise-limited sensor |
| `fpga_fixed` | double | fixpnt<32,24> | fixpnt<16,12> | FPGA fixed-point datapath |

A posit taxonomy grid adds single-type `posit<N, es>` configs for
N ∈ {8, 16, 32} and es ∈ {0, 1, 2} (`posit_8_0` … `posit_32_2`), where the
scalars use the same posit type. For the classical IIR filters the
coefficients are still designed and held in `double` (see below), so
`filt.process(signal, dtype="posit_8_2")` quantizes state and samples, not
coefficients. Query the live set at runtime with
`mpdsp.available_dtypes()`, and the sample-scalar bit width of a config with
`mpdsp.bits_of(dtype)`. The [API reference](../api_reference.md) lists them
all.

Coefficients are designed in `double` by default — design-time precision is
what keeps an IIR cascade well-conditioned (see the
[educational guide](https://github.com/stillwater-sc/mp-dsp/blob/main/docs/topics/mixed-precision-iir-filter-design.md)).
The classical IIR families (Butterworth, Chebyshev, Bessel, Legendre,
Elliptic) design in `double` unconditionally; `dtype=` on those filters
selects the *processing* path only. To measure what storing an
already-designed cascade in a type costs, use
`IIRFilter.pole_displacement(dtype)`.
For algorithms that don't have a design/runtime split (FFT, convolution,
Kalman), all three scalars use the target configuration.

## Quick start: the Python API

```python
import mpdsp
import numpy as np
import matplotlib.pyplot as plt

# --- Signal Processing ---
signal = mpdsp.sine(2000, frequency=440, sample_rate=44100)
window = mpdsp.blackman(2000)
freqs, psd = mpdsp.psd(signal * window, sample_rate=44100)

# --- Filtering ---
# Design and compare IIR filters across arithmetic types
filt = mpdsp.butterworth_lowpass(order=4, sample_rate=44100, cutoff=1000)
results = {}
for dtype in ["reference", "gpu_baseline", "posit_full", "half"]:
    results[dtype] = filt.process(signal, dtype=dtype)
    if dtype != "reference":
        sqnr = mpdsp.sqnr_db(results["reference"], results[dtype])
        print(f"  {dtype:20s}  SQNR = {sqnr:.1f} dB")

# --- Spectral Analysis ---
# fft / ifft / psd / periodogram / spectrogram all accept dtype=.
# Returned tuple is (real, imag).
real, imag = mpdsp.fft(signal, dtype="posit_full")

# --- Image Processing ---
img = mpdsp.checkerboard(256, 256, block_size=16)
noisy = mpdsp.add_noise(img, stddev=0.1)
denoised = mpdsp.gaussian_blur(noisy, sigma=1.5)
edges = mpdsp.canny(denoised, low_threshold=0.1, high_threshold=0.3)

# --- Analysis ---
print(f"  Stability margin: {filt.stability_margin():.4f}")
print(f"  Condition number: {filt.condition_number():.2e}")
print(f"  Worst sensitivity: {filt.worst_case_sensitivity():.4f}")
```

## Quick start: CSV plotting (no build required)

The plotting scripts work immediately with CSV output from the C++ precision
sweep, without building any nanobind module. They need pandas, matplotlib
and seaborn (the heatmap script imports seaborn):

```bash
pip install pandas matplotlib seaborn

# In the mixed-precision DSP repo:
cd build && ./applications/mp_comparison/iir_precision_sweep /tmp/csv_output

# In this repo:
python scripts/plot_precision.py /tmp/csv_output
python scripts/plot_heatmap.py /tmp/csv_output
python scripts/plot_pole_zero.py /tmp/csv_output
```

## Notebooks

The Jupyter notebooks under
[`notebooks/`](https://github.com/stillwater-sc/mp-dsp-python/tree/main/notebooks)
walk through mixed-precision IIR comparison, FIR design and window functions,
an interactive precision sweep, conditioning, estimation, image processing,
sensor noise precision analysis, and numerical analysis (stability,
sensitivity, condition).

## Interactive filter designer

```bash
pip install mpdsp[dashboard]
streamlit run scripts/plot_dashboard.py
```

The [dashboard guide](../dashboard.md) covers the install paths, a tab-by-tab
tour, and how to interpret the mixed-precision comparison.

## Layout

```
src/          nanobind module definition and per-module binding sources
python/mpdsp/ the Python package: public API, wrappers, plotting, I/O
notebooks/    Jupyter notebooks
scripts/      CSV plotting scripts and the Streamlit dashboard
tests/        pytest suite
docs/         this site's content
docs-site/    the Astro/Starlight site that publishes it
```
