---
title: Jupyter Notebooks
description: The mpdsp Jupyter notebooks, rendered with their outputs on GitHub
---

The notebooks under
[`notebooks/`](https://github.com/stillwater-sc/mp-dsp-python/tree/main/notebooks)
exercise the bindings end to end. GitHub renders each one with its outputs.

| Notebook | Topic |
|----------|-------|
| [`02_iir_precision.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/02_iir_precision.ipynb) | Mixed-precision IIR comparison |
| [`03_fir_and_windows.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/03_fir_and_windows.ipynb) | FIR design, window functions |
| [`04_interactive_precision.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/04_interactive_precision.ipynb) | Interactive precision sweep |
| [`05_conditioning.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/05_conditioning.ipynb) | Envelope, compression, AGC |
| [`06_estimation.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/06_estimation.ipynb) | Kalman tracking, LMS adaptive |
| [`07_image_processing.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/07_image_processing.ipynb) | 2D filtering, edge detection |
| [`08_sensor_noise.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/08_sensor_noise.ipynb) | Sensor noise precision analysis |
| [`09_numerical_analysis.ipynb`](https://github.com/stillwater-sc/mp-dsp-python/blob/main/notebooks/09_numerical_analysis.ipynb) | Stability, sensitivity, condition |

To run them locally, install the `notebook` extra, which adds Jupyter,
ipykernel, ipywidgets, matplotlib and seaborn:

```bash
pip install -e ".[notebook]"
jupyter notebook notebooks/
```
