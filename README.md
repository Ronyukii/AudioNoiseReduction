# CSC567 Group Project — Audio Noise Reduction Using Digital Filters

A simple Python + SciPy + Gradio GUI application for reducing unwanted audio noise using four practical IIR digital filter families (**Butterworth**, **Chebyshev I**, **Chebyshev II**, and **Elliptic**) applied in the time domain (`scipy.signal.sosfiltfilt`) and analyzed via single-sided FFT (`scipy.fft.rfft`).

---

## Quick Start

1. Activate the virtual environment and generate the synthetic demo WAV (if not already created):

   ```powershell
   .\.venv\Scripts\python.exe generate_sample_wav.py
   ```

2. Launch the Gradio GUI:

   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```

3. Open the local URL printed in the terminal (for example `http://127.0.0.1:7860`) in your browser.

---

## Project Files

- `app.py` — Gradio web GUI (3 tabs: Single Filter, Compare All 4 Families, Filter-Order Experiment).
- `dsp.py` — WAV loading/validation, stereo-to-mono conversion, SciPy SOS filter design & `sosfiltfilt`, single-sided FFT, and noise reduction metrics.
- `plotting.py` — Time-domain waveform, single-sided FFT, 4-family grid, and filter-order frequency response plots.
- `requirements.txt` — Python dependencies (`numpy`, `scipy`, `matplotlib`, `gradio`).

---
