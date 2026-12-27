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


def _is_bool(value: Any) -> bool:
    """Return True if value is a Python or NumPy boolean."""
    return isinstance(value, (bool, np.bool_))


def _require_finite_float(value: Any, name: str) -> float:
    """Validate that value is a non-boolean finite real number and return float."""
    if value is None or _is_bool(value):
        raise ValueError(f"{name} must be a valid finite number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid finite number.") from exc
    if not np.isfinite(num):
        raise ValueError(f"{name} must be a valid finite number.")
    return num


def _normalize_samples(raw_data: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D raw WAV integer or floating-point samples into float64 in [-1, 1]."""
    dtype = raw_data.dtype
    if dtype == np.uint8:
        normalized = (raw_data.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(dtype, np.signedinteger):
        info = np.iinfo(dtype)
        scale = float(abs(info.min))
        normalized = raw_data.astype(np.float64) / scale
    elif np.issubdtype(dtype, np.floating):
        if not np.all(np.isfinite(raw_data)):
            raise ValueError("Audio samples contain NaN or infinite values.")
        normalized = raw_data.astype(np.float64)
        peak = float(np.max(np.abs(normalized))) if normalized.size else 0.0
        if peak > 1.0:
            normalized = normalized / peak
    else:
        raise ValueError(f"Unsupported WAV sample data type: {dtype}")
    return np.clip(normalized, -1.0, 1.0)


def load_wav(filepath: str | Path | None) -> AudioData:
    """Load a WAV audio file, validate format, convert multi-channel audio to mono if needed."""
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
    elif raw_data.ndim == 2:
        original_channels = int(raw_data.shape[1])
        converted_to_mono = original_channels > 1
    else:
        raise ValueError(f"Unsupported WAV channel layout in '{path.name}'.")

    if np.issubdtype(raw_data.dtype, np.number) and not np.all(np.isfinite(raw_data)):
        raise ValueError(f"Audio file '{path.name}' contains NaN or infinite values.")

    normalized = _normalize_samples(raw_data)
    if normalized.ndim == 1:
        samples = normalized
    elif converted_to_mono:
        samples = normalized.mean(axis=1)
    else:
        samples = normalized[:, 0]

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
        original_channels=original_channels,
        converted_to_mono=converted_to_mono,
        duration_sec=duration_sec,
        num_samples=num_samples,
        samples=samples,
    )


def analyze_output_level(
    samples: np.ndarray, normalize: bool = False
) -> dict[str, Any]:
    """Inspect peak level, clipping statistics, and optional peak normalization gain."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return {
            "peak": 0.0,
            "would_clip": False,
            "clipped_samples": 0,
            "clipped_pct": 0.0,
            "normalized": False,
            "gain_factor": 1.0,
        }

    if not np.all(np.isfinite(arr)):
        raise ValueError("Output samples contain NaN or infinite values.")

    abs_arr = np.abs(arr)
    peak = float(np.max(abs_arr))
    clipped_samples = int(np.count_nonzero(abs_arr > 1.0))
    clipped_pct = (clipped_samples / float(arr.size)) * 100.0
    would_clip = peak > 1.0

    if normalize and peak > 1.0:
        normalized = True
        gain_factor = 1.0 / peak
    else:
        normalized = False
        gain_factor = 1.0

    return {
        "peak": peak,
        "would_clip": would_clip,
        "clipped_samples": clipped_samples,
        "clipped_pct": clipped_pct,
        "normalized": normalized,
        "gain_factor": gain_factor,
    }


def save_wav(
    filepath: str | Path,
    sample_rate: int,
    samples: np.ndarray,
    normalize: bool = False,
) -> str:
    """Save a normalized mono signal as a 16-bit PCM WAV file."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Cannot save WAV: samples contain NaN or infinite values.")
    if normalize and arr.size > 0:
        peak = float(np.max(np.abs(arr)))
        if peak > 1.0:
            arr = arr / peak
    pcm16 = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), int(sample_rate), pcm16)
    return str(out_path)


def format_audio_metadata(audio: AudioData) -> str:
    """Format WAV metadata into Markdown suitable for Report Table 2.1."""
    nyquist = audio.sample_rate / 2.0
    if audio.original_channels == 1:
        channel_desc = "Mono (1 channel)"
    elif audio.original_channels == 2:
        channel_desc = "Stereo (2 ch, converted to mono)"
    else:
        channel_desc = (
            f"Multi-channel ({audio.original_channels} ch, converted to mono)"
        )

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

    sr_float = _require_finite_float(sample_rate, "Sampling rate")
    if sr_float <= 0.0 or sr_float != int(sr_float):
        raise ValueError(f"Sampling rate must be a positive integer (got {sample_rate}).")
    sample_rate_int = int(sr_float)

    if order is None or _is_bool(order):
        raise ValueError("Filter order must be a valid integer.")
    try:
        order_float = float(order)
    except (TypeError, ValueError) as exc:
        raise ValueError("Filter order must be a valid integer.") from exc
    if not np.isfinite(order_float):
        raise ValueError("Filter order must be a valid integer.")
    if order_float != int(order_float):
        raise ValueError(f"Filter order must be an integer (got {order}).")
    order_int = int(order_float)
    if not (MIN_ORDER <= order_int <= MAX_ORDER):
        raise ValueError(
            f"Filter order must be between {MIN_ORDER} and {MAX_ORDER} (got {order_int})."
        )

    btype = FILTER_TYPES[filter_type_key]
    nyquist = sample_rate_int / 2.0

    c1 = _require_finite_float(cutoff1_hz, "Low / Cutoff frequency")

    if _is_bool(cutoff2_hz):
        raise ValueError("High cutoff frequency must be a valid finite number.")

    if btype in ("lowpass", "highpass"):
        if cutoff2_hz is not None:
            _require_finite_float(cutoff2_hz, "High cutoff frequency")
        if not (0.0 < c1 < nyquist):
            raise ValueError(
                f"Invalid cutoff frequency ({c1:.2f} Hz): must be > 0 Hz and < Nyquist ({nyquist:.2f} Hz)."
            )
        wn: float | list[float] = c1
        cutoff_label = f"{c1:.2f} Hz"
        c2_out: float | None = None
    else:
        if cutoff2_hz is None:
            raise ValueError(
                f"High cutoff frequency is required for {filter_type_key} and must be finite."
            )
        c2 = _require_finite_float(cutoff2_hz, "High cutoff frequency")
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
        c2_out = c2

    if _is_bool(rp_db):
        raise ValueError("Passband ripple rp must be a valid finite number.")
    if _is_bool(rs_db):
        raise ValueError("Stopband attenuation rs must be a valid finite number.")

    if rp_db is None:
        rp = 0.0
    else:
        rp = _require_finite_float(rp_db, "Passband ripple rp")

    if rs_db is None:
        rs = 0.0
    else:
        rs = _require_finite_float(rs_db, "Stopband attenuation rs")

    if family in ("Chebyshev I", "Elliptic") and (rp_db is None or rp <= 0.0):
        raise ValueError(
            f"Passband ripple rp must be > 0 dB for {family} (got {rp_db})."
        )
    if family in ("Chebyshev II", "Elliptic") and (rs_db is None or rs <= 0.0):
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
        "sample_rate": sample_rate_int,
        "nyquist": nyquist,
        "wn": wn,
        "cutoff1_hz": c1,
        "cutoff2_hz": c2_out,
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


def _required_sosfiltfilt_padlen(sos: np.ndarray) -> int:
    """Compute SciPy's default padlen for sosfiltfilt given an SOS matrix."""
    n_sections = int(sos.shape[0])
    ntaps = 2 * n_sections + 1
    ntaps -= int(min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0)))
    return 3 * ntaps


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

    padlen = _required_sosfiltfilt_padlen(sos)
    min_required = padlen + 1
    n_samples = int(audio.samples.shape[0])
    if n_samples <= padlen:
        raise ValueError(
            f"Audio signal is too short ({n_samples} samples) for {params['family']} "
            f"{params['filter_type_key']} of order {params['order']}: at least {min_required} "
            f"samples are required for zero-phase filtering. Use a lower filter order or longer audio."
        )

    try:
        filtered = signal.sosfiltfilt(sos, audio.samples)
    except ValueError as exc:
        if "padlen" in str(exc).lower():
            raise ValueError(
                f"Audio signal is too short ({n_samples} samples) for {params['family']} "
                f"{params['filter_type_key']} of order {params['order']}: at least {min_required} "
                f"samples are required for zero-phase filtering. Use a lower filter order or longer audio."
            ) from exc
        raise ValueError(f"Filter execution failed: {exc}") from exc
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


def _compute_attenuation_db(before: float, after: float) -> float | None:
    """Compute attenuation in dB as 20*log10(before / after)."""
    if before <= 0.0:
        return None
    if after == 0.0:
        return float("inf")
    if after < 0.0:
        return None
    return float(20.0 * np.log10(before / after))


def measure_noise_reduction(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    mag_after: np.ndarray,
    target_freq_hz: float,
    bandwidth_hz: float = 2.0,
    btype: str | None = None,
    cutoff1_hz: float | None = None,
    cutoff2_hz: float | None = None,
) -> dict[str, Any]:
    """Measure FFT magnitude reduction, dB attenuation, band RMS reduction, and passband preservation."""
    if freqs.size == 0:
        raise ValueError("Frequency array is empty.")

    target = _require_finite_float(target_freq_hz, "Target noise frequency")
    nyquist = float(freqs[-1])
    if not (0.0 <= target <= nyquist):
        raise ValueError(
            f"Target noise frequency ({target:.2f} Hz) must be between 0 Hz and Nyquist ({nyquist:.2f} Hz)."
        )

    bw = _require_finite_float(bandwidth_hz, "Measurement bandwidth")
    if bw < 0.0:
        raise ValueError(f"Measurement bandwidth must be >= 0 Hz (got {bw}).")

    idx = int(np.argmin(np.abs(freqs - target)))
    measured_freq = float(freqs[idx])
    m_before = float(mag_before[idx])
    m_after = float(mag_after[idx])
    reduction_pct = (
        ((m_before - m_after) / m_before) * 100.0 if m_before > 0.0 else None
    )
    attenuation_db = _compute_attenuation_db(m_before, m_after)

    band_mask = np.abs(freqs - target) <= bw
    if np.any(band_mask):
        band_rms_before = float(np.sqrt(np.mean(np.square(mag_before[band_mask]))))
        band_rms_after = float(np.sqrt(np.mean(np.square(mag_after[band_mask]))))
    else:
        band_rms_before = m_before
        band_rms_after = m_after

    band_reduction_pct = (
        ((band_rms_before - band_rms_after) / band_rms_before) * 100.0
        if band_rms_before > 0.0
        else None
    )
    band_attenuation_db = _compute_attenuation_db(band_rms_before, band_rms_after)

    passband_preservation_pct: float | None = None
    if btype is not None and cutoff1_hz is not None:
        c1 = _require_finite_float(cutoff1_hz, "Cutoff 1 frequency")
        passband_mask: np.ndarray | None = None
        if btype == "lowpass":
            passband_mask = (freqs > 0.0) & (freqs <= c1)
        elif btype == "highpass":
            passband_mask = (freqs > 0.0) & (freqs >= c1)
        elif btype in ("bandpass", "bandstop") and cutoff2_hz is not None:
            c2 = _require_finite_float(cutoff2_hz, "Cutoff 2 frequency")
            if btype == "bandpass":
                passband_mask = (freqs > 0.0) & (freqs >= c1) & (freqs <= c2)
            else:
                passband_mask = (freqs > 0.0) & ((freqs < c1) | (freqs > c2))

        if passband_mask is not None and np.any(passband_mask):
            pb_before = mag_before[passband_mask]
            pb_after = mag_after[passband_mask]
            rms_before = float(np.sqrt(np.mean(np.square(pb_before))))
            if rms_before > 0.0:
                rmse_diff = float(np.sqrt(np.mean(np.square(pb_after - pb_before))))
                passband_preservation_pct = max(
                    0.0, (1.0 - rmse_diff / rms_before) * 100.0
                )

    return {
        "requested_freq_hz": target,
        "measured_freq_hz": measured_freq,
        "m_before": m_before,
        "m_after": m_after,
        "reduction_pct": reduction_pct,
        "attenuation_db": attenuation_db,
        "bandwidth_hz": bw,
        "band_rms_before": band_rms_before,
        "band_rms_after": band_rms_after,
        "band_reduction_pct": band_reduction_pct,
        "band_attenuation_db": band_attenuation_db,
        "passband_preservation_pct": passband_preservation_pct,
    }


def safe_stem(filename: str) -> str:
    """Sanitize a filename's stem for safe cross-platform output naming."""
    stem = Path(filename).stem
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem) or "audio"


_safe_stem = safe_stem


def make_output_filename(
    audio_filename: str,
    family: str,
    btype: str,
    order: int,
    suffix: str = "",
) -> str:
    """Create a descriptive output WAV filename with optional collision-avoiding suffix."""
    stem = safe_stem(audio_filename)
    fam_slug = family.lower().replace(" ", "_")
    clean_suffix = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in suffix.strip()
    ).strip("_")
    suffix_part = f"_{clean_suffix}" if clean_suffix else ""
    return f"{stem}_{fam_slug}_{btype}_ord{order}{suffix_part}.wav"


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
    normalize_output: bool = False,
    precomputed_fft: tuple[np.ndarray, np.ndarray] | None = None,
    filename_suffix: str = "",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Run all four filter families with identical settings and export filtered WAVs."""
    if precomputed_fft is not None:
        freqs, mag_before = precomputed_fft
    else:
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
        metrics = measure_noise_reduction(
            freqs,
            mag_before,
            mag_after,
            target_freq_hz,
            btype=params["btype"],
            cutoff1_hz=params["cutoff1_hz"],
            cutoff2_hz=params["cutoff2_hz"],
        )
        level_info = analyze_output_level(filtered, normalize=normalize_output)
        wav_name = make_output_filename(
            audio.filename,
            family,
            params["btype"],
            params["order"],
            suffix=filename_suffix,
        )
        wav_path = save_wav(
            out_dir / wav_name,
            audio.sample_rate,
            filtered,
            normalize=normalize_output,
        )
        results.append(
            {
                "family": family,
                "params": params,
                "sos": sos,
                "filtered": filtered,
                "mag_after": mag_after,
                "metrics": metrics,
                "level_info": level_info,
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
    normalize_output: bool = False,
    precomputed_fft: tuple[np.ndarray, np.ndarray] | None = None,
    output_dir: str | Path | None = None,
    filename_suffix: str = "",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compare one filter family across multiple filter orders with fixed settings."""
    if not orders:
        raise ValueError("Please provide at least one filter order for the experiment.")

    if precomputed_fft is not None:
        freqs, mag_before = precomputed_fft
    else:
        freqs, mag_before = compute_single_sided_fft(audio.samples, audio.sample_rate)

    out_dir: Path | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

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
        metrics = measure_noise_reduction(
            freqs,
            mag_before,
            mag_after,
            target_freq_hz,
            btype=params["btype"],
            cutoff1_hz=params["cutoff1_hz"],
            cutoff2_hz=params["cutoff2_hz"],
        )
        level_info = analyze_output_level(filtered, normalize=normalize_output)
        entry: dict[str, Any] = {
            "order": params["order"],
            "params": params,
            "sos": sos,
            "filtered": filtered,
            "mag_after": mag_after,
            "metrics": metrics,
            "level_info": level_info,
        }
        if out_dir is not None:
            wav_name = make_output_filename(
                audio.filename,
                params["family"],
                params["btype"],
                params["order"],
                suffix=filename_suffix,
            )
            entry["wav_path"] = save_wav(
                out_dir / wav_name,
                audio.sample_rate,
                filtered,
                normalize=normalize_output,
            )
        results.append(entry)
    return freqs, mag_before, results
