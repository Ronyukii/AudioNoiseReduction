"""Core digital signal processing functions for CSC567 Audio Noise Reduction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

FILTER_FAMILIES: list[str] = [
    "Butterworth",
    "Chebyshev I",
    "Chebyshev II",
    "Elliptic",
]

FILTER_TYPES: dict[str, str] = {
    "Band-stop (BSF)": "bandstop",
    "Low-pass (LPF)": "lowpass",
    "High-pass (HPF)": "highpass",
    "Band-pass (BPF)": "bandpass",
}

MIN_ORDER = 1
MAX_ORDER = 10
MIN_SAMPLES = 64


@dataclass(frozen=True)
class AudioData:
    """Normalized mono audio signal and associated WAV metadata."""

    filename: str
    sample_rate: int
    original_channels: int
    converted_to_mono: bool
    duration_sec: float
    num_samples: int
    samples: np.ndarray


def _normalize_samples(raw_data: np.ndarray) -> np.ndarray:
    """Convert raw WAV integer or floating-point samples into float64 in [-1, 1]."""
    dtype = raw_data.dtype
    if dtype == np.uint8:
        normalized = (raw_data.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(dtype, np.signedinteger):
        info = np.iinfo(dtype)
        scale = float(abs(info.min))
        normalized = raw_data.astype(np.float64) / scale
    elif np.issubdtype(dtype, np.floating):
        normalized = raw_data.astype(np.float64)
        peak = float(np.max(np.abs(normalized))) if normalized.size else 0.0
        if peak > 1.0:
            normalized = normalized / peak
    else:
        raise ValueError(f"Unsupported WAV sample data type: {dtype}")
    return np.clip(normalized, -1.0, 1.0)


def load_wav(filepath: str | Path | None) -> AudioData:
    """Load a WAV audio file, validate format, convert stereo to mono if needed."""
    if not filepath:
        raise ValueError("No file provided: please upload a valid .wav audio file.")

    path = Path(filepath)
    if path.suffix.lower() != ".wav":
        raise ValueError(
            f"Invalid file type '{path.suffix or 'unknown'}': please upload a valid .wav audio file."
        )
    if not path.is_file():
        raise ValueError(f"Audio file not found: {path.name}")

    try:
        sample_rate, raw_data = wavfile.read(str(path))
    except Exception as exc:
        raise ValueError(
            f"Unable to read '{path.name}' as a valid WAV audio file: {exc}"
        ) from exc

    if raw_data.size == 0:
        raise ValueError(f"Audio file '{path.name}' is empty.")

    if raw_data.ndim == 1:
        original_channels = 1
        converted_to_mono = False
        mono_raw = raw_data
    elif raw_data.ndim == 2:
        original_channels = raw_data.shape[1]
        converted_to_mono = original_channels > 1
        mono_raw = raw_data.astype(np.float64).mean(axis=1) if converted_to_mono else raw_data[:, 0]
        if converted_to_mono:
            # Preserve proper scaling before float conversion when integer stereo was averaged.
            if raw_data.dtype == np.uint8:
                samples = (mono_raw - 128.0) / 128.0
                samples = np.clip(samples, -1.0, 1.0)
            elif np.issubdtype(raw_data.dtype, np.signedinteger):
                scale = float(abs(np.iinfo(raw_data.dtype).min))
                samples = np.clip(mono_raw / scale, -1.0, 1.0)
            else:
                samples = _normalize_samples(mono_raw)
        else:
            samples = _normalize_samples(mono_raw)
    else:
        raise ValueError(f"Unsupported WAV channel layout in '{path.name}'.")

    if raw_data.ndim == 1:
        samples = _normalize_samples(mono_raw)

    if not np.all(np.isfinite(samples)):
        raise ValueError(f"Audio file '{path.name}' contains NaN or infinite values.")

    num_samples = int(samples.shape[0])
    if num_samples < MIN_SAMPLES:
        raise ValueError(
            f"Audio file '{path.name}' is too short ({num_samples} samples; minimum {MIN_SAMPLES})."
        )

    if sample_rate <= 0:
        raise ValueError(f"Invalid sampling rate ({sample_rate} Hz) in '{path.name}'.")

    duration_sec = num_samples / float(sample_rate)
    return AudioData(
        filename=path.name,
        sample_rate=int(sample_rate),
        original_channels=int(original_channels),
        converted_to_mono=converted_to_mono,
        duration_sec=duration_sec,
        num_samples=num_samples,
        samples=samples,
    )


def save_wav(filepath: str | Path, sample_rate: int, samples: np.ndarray) -> str:
    """Save a normalized mono signal as a 16-bit PCM WAV file."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), int(sample_rate), pcm16)
    return str(out_path)


def format_audio_metadata(audio: AudioData) -> str:
    """Format WAV metadata into Markdown suitable for Report Table 2.1."""
    nyquist = audio.sample_rate / 2.0
    if audio.converted_to_mono:
        channel_desc = f"Stereo ({audio.original_channels} ch, converted to mono)"
    else:
        channel_desc = "Mono (1 channel)"

    return "\n".join(
        [
            "### Audio Metadata (Report Table 2.1)",
            "| Audio Attribute | Value |",
            "| :--- | :--- |",
            f"| **Filename** | `{audio.filename}` |",
            f"| **Duration** | {audio.duration_sec:.2f} seconds |",
            f"| **Sampling Rate** | {audio.sample_rate:,} Hz |",
            f"| **Nyquist Frequency** | {nyquist:,.1f} Hz |",
            f"| **Channels** | {channel_desc} |",
            f"| **Total Samples** | {audio.num_samples:,} |",
        ]
    )


def validate_filter_params(
    family: str,
    filter_type_key: str,
    order: int | float,
    sample_rate: int,
    cutoff1_hz: float,
    cutoff2_hz: float | None,
    rp_db: float,
    rs_db: float,
) -> dict[str, Any]:
    """Validate digital filter parameters and return normalized specification dict."""
    if family not in FILTER_FAMILIES:
        raise ValueError(
            f"Unsupported filter family '{family}'. Choose from: {', '.join(FILTER_FAMILIES)}."
        )
    if filter_type_key not in FILTER_TYPES:
        raise ValueError(
            f"Unsupported filter type '{filter_type_key}'. Choose from: {', '.join(FILTER_TYPES)}."
        )

    if order is None or not np.isfinite(order):
        raise ValueError("Filter order must be a valid integer.")
    if float(order) != int(order):
        raise ValueError(f"Filter order must be an integer (got {order}).")
    order_int = int(order)
    if not (MIN_ORDER <= order_int <= MAX_ORDER):
        raise ValueError(
            f"Filter order must be between {MIN_ORDER} and {MAX_ORDER} (got {order_int})."
        )

    btype = FILTER_TYPES[filter_type_key]
    nyquist = sample_rate / 2.0

    if cutoff1_hz is None or not np.isfinite(cutoff1_hz):
        raise ValueError("Low / Cutoff frequency must be a valid finite number.")
    c1 = float(cutoff1_hz)

    if btype in ("lowpass", "highpass"):
        if not (0.0 < c1 < nyquist):
            raise ValueError(
                f"Invalid cutoff frequency ({c1:.2f} Hz): must be > 0 Hz and < Nyquist ({nyquist:.2f} Hz)."
            )
        wn: float | list[float] = c1
        cutoff_label = f"{c1:.2f} Hz"
    else:
        if cutoff2_hz is None or not np.isfinite(cutoff2_hz):
            raise ValueError(
                f"High cutoff frequency is required for {filter_type_key} and must be finite."
            )
        c2 = float(cutoff2_hz)
        if not (0.0 < c1 < nyquist) or not (0.0 < c2 < nyquist):
            raise ValueError(
                f"Cutoff frequencies ({c1:.2f} Hz, {c2:.2f} Hz) must both lie strictly between 0 Hz and Nyquist ({nyquist:.2f} Hz)."
            )
        if c1 >= c2:
            raise ValueError(
                f"Low cutoff frequency ({c1:.2f} Hz) must be strictly less than High cutoff frequency ({c2:.2f} Hz)."
            )
        wn = [c1, c2]
        cutoff_label = f"{c1:.2f} – {c2:.2f} Hz"

    rp = float(rp_db) if rp_db is not None else 0.0
    rs = float(rs_db) if rs_db is not None else 0.0

    if family in ("Chebyshev I", "Elliptic") and (not np.isfinite(rp) or rp <= 0.0):
        raise ValueError(
            f"Passband ripple rp must be > 0 dB for {family} (got {rp_db})."
        )
    if family in ("Chebyshev II", "Elliptic") and (not np.isfinite(rs) or rs <= 0.0):
        raise ValueError(
            f"Stopband attenuation rs must be > 0 dB for {family} (got {rs_db})."
        )
    if family == "Elliptic" and rs <= rp:
        raise ValueError(
            f"For Elliptic filters, stopband attenuation rs ({rs:.2f} dB) must be greater than passband ripple rp ({rp:.2f} dB)."
        )

    return {
        "family": family,
        "filter_type_key": filter_type_key,
        "btype": btype,
        "order": order_int,
        "sample_rate": int(sample_rate),
        "nyquist": nyquist,
        "wn": wn,
        "cutoff1_hz": c1,
        "cutoff2_hz": float(cutoff2_hz) if btype in ("bandpass", "bandstop") else None,
        "cutoff_label": cutoff_label,
        "rp_db": rp,
        "rs_db": rs,
    }


def design_filter_sos(
    family: str,
    btype: str,
    order: int,
    sample_rate: int,
    wn: float | list[float],
    rp_db: float,
    rs_db: float,
) -> np.ndarray:
    """Design an IIR digital filter in second-order sections (SOS) form."""
    kwargs = {"btype": btype, "output": "sos", "fs": sample_rate}
    if family == "Butterworth":
        return signal.butter(order, wn, **kwargs)
    if family == "Chebyshev I":
        return signal.cheby1(order, rp_db, wn, **kwargs)
    if family == "Chebyshev II":
        return signal.cheby2(order, rs_db, wn, **kwargs)
    if family == "Elliptic":
        return signal.ellip(order, rp_db, rs_db, wn, **kwargs)
    raise ValueError(f"Unsupported filter family '{family}'.")


def format_ripple_attenuation(family: str, rp_db: float, rs_db: float) -> str:
    """Human-readable ripple/attenuation summary for tables."""
    if family == "Butterworth":
        return "N/A (maximally flat)"
    if family == "Chebyshev I":
        return f"rp = {rp_db:.2f} dB"
    if family == "Chebyshev II":
        return f"rs = {rs_db:.2f} dB"
    if family == "Elliptic":
        return f"rp = {rp_db:.2f} dB, rs = {rs_db:.2f} dB"
    return "-"


def apply_filter(
    audio: AudioData,
    family: str,
    filter_type_key: str,
    order: int | float,
    cutoff1_hz: float,
    cutoff2_hz: float | None = None,
    rp_db: float = 1.0,
    rs_db: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Validate parameters, design SOS filter, and apply zero-phase sosfiltfilt."""
    params = validate_filter_params(
        family=family,
        filter_type_key=filter_type_key,
        order=order,
        sample_rate=audio.sample_rate,
        cutoff1_hz=cutoff1_hz,
        cutoff2_hz=cutoff2_hz,
        rp_db=rp_db,
        rs_db=rs_db,
    )

    sos = design_filter_sos(
        family=params["family"],
        btype=params["btype"],
        order=params["order"],
        sample_rate=params["sample_rate"],
        wn=params["wn"],
        rp_db=params["rp_db"],
        rs_db=params["rs_db"],
    )

    try:
        filtered = signal.sosfiltfilt(sos, audio.samples)
    except Exception as exc:
        raise ValueError(f"Filter execution failed: {exc}") from exc

    if not np.all(np.isfinite(filtered)):
        raise ValueError(
            "Filter became numerically unstable for these settings (non-finite output). Try a lower order or wider bandwidth."
        )

    return filtered, sos, params


def compute_single_sided_fft(
    samples: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided amplitude magnitude spectrum using scipy.fft.rfft."""
    n = int(samples.shape[0])
    freqs = fft.rfftfreq(n, d=1.0 / float(sample_rate))
    spectrum = fft.rfft(samples)
    mag = np.abs(spectrum) / float(n)
    if n > 1:
        if n % 2 == 0:
            mag[1:-1] *= 2.0
        else:
            mag[1:] *= 2.0
    return freqs, mag


def measure_noise_reduction(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    mag_after: np.ndarray,
    target_freq_hz: float,
) -> dict[str, Any]:
    """Measure FFT magnitude before/after filtering and percentage reduction at target frequency."""
    if target_freq_hz is None or not np.isfinite(target_freq_hz):
        raise ValueError("Target noise frequency must be a valid finite number.")
    target = float(target_freq_hz)
    nyquist = float(freqs[-1])
    if not (0.0 <= target <= nyquist):
        raise ValueError(
            f"Target noise frequency ({target:.2f} Hz) must be between 0 Hz and Nyquist ({nyquist:.2f} Hz)."
        )

    idx = int(np.argmin(np.abs(freqs - target)))
    measured_freq = float(freqs[idx])
    m_before = float(mag_before[idx])
    m_after = float(mag_after[idx])
    reduction_pct = (
        ((m_before - m_after) / m_before) * 100.0 if m_before > 0.0 else None
    )

    return {
        "requested_freq_hz": target,
        "measured_freq_hz": measured_freq,
        "m_before": m_before,
        "m_after": m_after,
        "reduction_pct": reduction_pct,
    }


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem) or "audio"


def make_output_filename(
    audio_filename: str, family: str, btype: str, order: int
) -> str:
    """Create a descriptive output WAV filename."""
    stem = _safe_stem(audio_filename)
    fam_slug = family.lower().replace(" ", "_")
    return f"{stem}_{fam_slug}_{btype}_ord{order}.wav"


def compare_all_families(
    audio: AudioData,
    filter_type_key: str,
    order: int | float,
    cutoff1_hz: float,
    cutoff2_hz: float | None,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    output_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Run all four filter families with identical settings and export filtered WAVs."""
    freqs, mag_before = compute_single_sided_fft(audio.samples, audio.sample_rate)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for family in FILTER_FAMILIES:
        filtered, sos, params = apply_filter(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            order=order,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=cutoff2_hz,
            rp_db=rp_db,
            rs_db=rs_db,
        )
        _, mag_after = compute_single_sided_fft(filtered, audio.sample_rate)
        metrics = measure_noise_reduction(freqs, mag_before, mag_after, target_freq_hz)
        wav_name = make_output_filename(
            audio.filename, family, params["btype"], params["order"]
        )
        wav_path = save_wav(out_dir / wav_name, audio.sample_rate, filtered)
        results.append(
            {
                "family": family,
                "params": params,
                "sos": sos,
                "filtered": filtered,
                "mag_after": mag_after,
                "metrics": metrics,
                "wav_path": wav_path,
            }
        )
    return freqs, mag_before, results


def run_order_experiment(
    audio: AudioData,
    family: str,
    filter_type_key: str,
    orders: list[int],
    cutoff1_hz: float,
    cutoff2_hz: float | None,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compare one filter family across multiple filter orders with fixed settings."""
    if not orders:
        raise ValueError("Please provide at least one filter order for the experiment.")

    freqs, mag_before = compute_single_sided_fft(audio.samples, audio.sample_rate)
    results: list[dict[str, Any]] = []
    for ord_val in orders:
        filtered, sos, params = apply_filter(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            order=ord_val,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=cutoff2_hz,
            rp_db=rp_db,
            rs_db=rs_db,
        )
        _, mag_after = compute_single_sided_fft(filtered, audio.sample_rate)
        metrics = measure_noise_reduction(freqs, mag_before, mag_after, target_freq_hz)
        results.append(
            {
                "order": params["order"],
                "params": params,
                "sos": sos,
                "filtered": filtered,
                "mag_after": mag_after,
                "metrics": metrics,
            }
        )
    return freqs, mag_before, results
