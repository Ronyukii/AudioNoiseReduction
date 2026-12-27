# CSC567 Group Project — Audio Noise Reduction Using Digital Filters

A Python + SciPy + Gradio GUI application for reducing unwanted audio noise using four practical IIR digital filter families (**Butterworth**, **Chebyshev I**, **Chebyshev II**, and **Elliptic**) applied in the time domain with zero-phase filtering (`scipy.signal.sosfiltfilt`) and analyzed via single-sided FFT (`scipy.fft.rfft`).

---

## Quick Start

### One-Click Launch (Recommended)

**Windows (double-click in File Explorer or run from terminal):**

- **`run_app.bat`** — Automatically sets up `.venv`, installs dependencies if needed, launches the Gradio GUI, and opens it in your browser.
- **`generate_demo.bat`** — Generates the 30-second synthetic noisy demo WAV (`sample_noisy_audio.wav`, 50 Hz mains hum) with one click.
- **`run_tests.bat`** — Installs `pytest` if needed and runs the full automated test suite.

**macOS / Linux:**

```bash
chmod +x run_app.sh
./run_app.sh
```

---

### Manual Setup (Optional)

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

### 2. Optional: Generate a synthetic demo WAV

You can click **Load Demo WAV** directly inside the GUI, or generate a demo file from the CLI:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe generate_sample_wav.py
```

**macOS / Linux:**

```bash
./.venv/bin/python generate_sample_wav.py
```

Available CLI options: `--output`, `--duration`, `--sample-rate`, `--noise-freq`.

### 3. Launch the Gradio GUI

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe app.py
```

**macOS / Linux:**

```bash
./.venv/bin/python app.py
```

Open the local URL printed in the terminal (for example `http://127.0.0.1:7860`) in your browser.

---

## Running Tests

Install `pytest` into the virtual environment (kept out of runtime `requirements.txt`):

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest
```

**macOS / Linux:**

```bash
./.venv/bin/python -m pip install pytest
./.venv/bin/python -m pytest
```

---

## Project Files

- `run_app.bat` / `run_app.sh` — One-click launchers (auto-create `.venv`, install dependencies, start `app.py`, and open the browser).
- `generate_demo.bat` — One-click Windows script to generate the 30 s demo WAV.
- `run_tests.bat` — One-click Windows script to run the `pytest` suite.
- `app.py` — Gradio web GUI (3 tabs: Single Filter, Compare All 4 Families, Filter-Order Experiment).
- `dsp.py` — WAV loading/validation, stereo-to-mono conversion, SciPy SOS filter design & `sosfiltfilt`, single-sided FFT, clipping analysis, and noise reduction metrics.
- `plotting.py` — Time-domain waveform, single-sided FFT, 4-family comparison grid, and filter-order effective zero-phase response plots.
- `generate_sample_wav.py` — Standalone script and reusable helper (`generate_demo_wav`) to synthesize a noisy 16-bit PCM demo WAV with mains hum and mild hiss.
- `tests/` — Automated `pytest` test suite covering DSP, plotting, Gradio GUI callbacks (`app.py`), and demo WAV generation.
- `requirements.txt` — Runtime Python dependencies (`numpy`, `scipy`, `matplotlib`, `gradio`).
