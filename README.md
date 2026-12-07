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
- `generate_sample_wav.py` — Generates `sample_audio/demo_50hz_hum.wav` (30 s, 16 kHz, mono) for quick testing.
- `test_app.py` — Automated unit and integration tests for DSP, validation, and GUI callbacks.
- `requirements.txt` — Python dependencies (`numpy`, `scipy`, `matplotlib`, `gradio`).

---

## How the GUI Maps to Your CSC567 Report

| GUI Section | Report Section / Deliverable |
| :--- | :--- |
| **Top Audio Upload & Metadata** | **Section 2.1 (Table 2.1):** Filename, duration, sampling rate, channels (notes stereo-to-mono conversion), and Original Audio playback. |
| **Tab 1: Single Filter** | **Section 2.2–2.3 & Section 5 GUI Requirements:** Original & filtered waveforms, single-sided FFT, playback, filtered WAV download, and input validation error handling (**Table 4.3**). |
| **Tab 2: Compare All 4 Families** | **Tables 3.3 & 4.2 + Section 6:** Runs Butterworth, Chebyshev I, Chebyshev II, and Elliptic with identical cutoff/order settings, computes $M_{\text{before}}$, $M_{\text{after}}$, and Magnitude Reduction (%), and exports all 4 filtered WAV files. |
| **Tab 3: Filter-Order Experiment** | **Sections 3.5 & 4.4:** Compares one filter family across three orders (default: `2`, `4`, `6`) showing frequency response (`sosfreqz`) and filtered FFT spectra. |

---

## Important Note for Final Submission

`sample_audio/demo_50hz_hum.wav` is a **synthetic test clip** generated only so you can immediately try out the application. For your final CSC567 report and MS Teams submission, use a **real 30–60 second WAV recording** (either recorded by your group or downloaded from a source you can properly cite in APA format in Section 2.1 and References).
