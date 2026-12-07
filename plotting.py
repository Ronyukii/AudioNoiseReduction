"""Matplotlib plotting helpers for CSC567 Audio Noise Reduction."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure
import numpy as np
from scipy import signal

from dsp import AudioData


def _downsample_for_plot(
    samples: np.ndarray, sample_rate: int, max_points: int = 80_000
) -> tuple[np.ndarray, np.ndarray]:
    """Return time (s) and amplitude arrays downsampled for responsive waveform plotting."""
    n = samples.shape[0]
    if n <= max_points:
        times = np.arange(n, dtype=np.float64) / float(sample_rate)
        return times, samples

    step = max(1, n // max_points)
    trimmed_len = (n // step) * step
    reshaped = samples[:trimmed_len].reshape(-1, step)
    mins = reshaped.min(axis=1)
    maxs = reshaped.max(axis=1)
    # Interleave min/max envelope per bin so peaks are faithfully preserved.
    envelope = np.empty(mins.size * 2, dtype=np.float64)
    envelope[0::2] = mins
    envelope[1::2] = maxs
    bin_centers = (np.arange(mins.size, dtype=np.float64) + 0.5) * (
        step / float(sample_rate)
    )
    times = np.repeat(bin_centers, 2)
    return times, envelope


def _freq_slice(
    freqs: np.ndarray, max_freq_hz: float | None
) -> tuple[np.ndarray, slice]:
    """Return frequency slice up to max_freq_hz (or full Nyquist if <= 0)."""
    if max_freq_hz is None or max_freq_hz <= 0.0 or max_freq_hz >= freqs[-1]:
        return freqs, slice(None)
    mask = freqs <= max_freq_hz
    end_idx = int(np.count_nonzero(mask))
    end_idx = max(end_idx, 2)
    return freqs[:end_idx], slice(0, end_idx)


def plot_waveforms(
    audio: AudioData,
    filtered: np.ndarray,
    title_suffix: str = "",
) -> Figure:
    """Create a two-panel figure comparing original and filtered time-domain waveforms."""
    t_orig, y_orig = _downsample_for_plot(audio.samples, audio.sample_rate)
    t_filt, y_filt = _downsample_for_plot(filtered, audio.sample_rate)

    fig = Figure(figsize=(9, 5), dpi=110)
    ax1, ax2 = fig.subplots(2, 1, sharex=True, sharey=True)

    ax1.plot(t_orig, y_orig, color="#2563eb", linewidth=0.6)
    ax1.set_title("Original Time-Domain Waveform", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)

    filt_title = "Filtered Time-Domain Waveform"
    if title_suffix:
        filt_title += f" ({title_suffix})"
    ax2.plot(t_filt, y_filt, color="#059669", linewidth=0.6)
    ax2.set_title(filt_title, fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Amplitude")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_fft_comparison(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    mag_after: np.ndarray,
    target_freq_hz: float | None = None,
    max_freq_hz: float | None = 500.0,
    title_suffix: str = "",
) -> Figure:
    """Create a two-panel figure comparing original and filtered single-sided FFT spectra."""
    f_plot, sl = _freq_slice(freqs, max_freq_hz)
    m_before = mag_before[sl]
    m_after = mag_after[sl]

    ymax = float(max(np.max(m_before), np.max(m_after), 1e-9)) * 1.12

    fig = Figure(figsize=(9, 5), dpi=110)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    ax1.plot(f_plot, m_before, color="#dc2626", linewidth=0.9)
    ax1.set_title(
        "Original Single-Sided FFT Magnitude Spectrum", fontsize=11, fontweight="bold"
    )
    ax1.set_ylabel("Magnitude")
    ax1.set_ylim(0.0, ymax)
    ax1.grid(True, alpha=0.3)

    filt_title = "Filtered Single-Sided FFT Magnitude Spectrum"
    if title_suffix:
        filt_title += f" ({title_suffix})"
    ax2.plot(f_plot, m_after, color="#059669", linewidth=0.9)
    ax2.set_title(filt_title, fontsize=11, fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.set_ylim(0.0, ymax)
    ax2.grid(True, alpha=0.3)

    if target_freq_hz is not None and 0.0 <= target_freq_hz <= f_plot[-1]:
        for ax in (ax1, ax2):
            ax.axvline(
                target_freq_hz,
                color="#4b5563",
                linestyle="--",
                linewidth=1.0,
                label=f"Target: {target_freq_hz:.1f} Hz",
            )
            ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig


def plot_four_families_fft(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    results: list[dict[str, Any]],
    target_freq_hz: float | None = None,
    max_freq_hz: float | None = 500.0,
) -> Figure:
    """Plot a 2x2 grid comparing original vs filtered FFT spectra for all 4 families."""
    f_plot, sl = _freq_slice(freqs, max_freq_hz)
    m_before = mag_before[sl]
    ymax = float(max(np.max(m_before), 1e-9)) * 1.12

    fig = Figure(figsize=(10, 6.5), dpi=110)
    axes = fig.subplots(2, 2, sharex=True, sharey=True).flatten()
    colors = ["#2563eb", "#7c3aed", "#0891b2", "#059669"]

    for ax, res, color in zip(axes, results, colors):
        m_after = res["mag_after"][sl]
        red = res["metrics"]["reduction_pct"]
        red_str = f"{red:.2f}%" if red is not None else "N/A"
        ax.plot(f_plot, m_before, color="#9ca3af", linewidth=0.8, label="Original")
        ax.plot(f_plot, m_after, color=color, linewidth=1.0, label="Filtered")
        if target_freq_hz is not None and 0.0 <= target_freq_hz <= f_plot[-1]:
            ax.axvline(target_freq_hz, color="#dc2626", linestyle="--", linewidth=0.9)
        ax.set_title(
            f"{res['family']} (Reduction: {red_str})", fontsize=10, fontweight="bold"
        )
        ax.set_ylim(0.0, ymax)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[2].set_xlabel("Frequency (Hz)")
    axes[3].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude")
    axes[2].set_ylabel("Magnitude")
    fig.suptitle(
        "Comparison of Four Digital Filter Families (FFT Magnitude Spectrum)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_order_experiment(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    results: list[dict[str, Any]],
    sample_rate: int,
    target_freq_hz: float | None = None,
    max_freq_hz: float | None = 500.0,
) -> Figure:
    """Plot filter magnitude response (dB) and filtered FFT spectra across three orders."""
    f_plot, sl = _freq_slice(freqs, max_freq_hz)
    m_before = mag_before[sl]
    freq_limit = float(f_plot[-1])

    fig = Figure(figsize=(9.5, 6), dpi=110)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    palette = ["#2563eb", "#d97706", "#059669", "#7c3aed"]

    # Panel 1: Theoretical SOS frequency response (shows transition sharpness & attenuation).
    w_hz = np.linspace(0.0, freq_limit, 2000)
    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        _, h = signal.sosfreqz(res["sos"], worN=w_hz, fs=sample_rate)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        ax1.plot(
            w_hz,
            mag_db,
            color=color,
            linewidth=1.3,
            label=f"Order {res['order']}",
        )

    family_name = results[0]["params"]["family"]
    btype_label = results[0]["params"]["filter_type_key"]
    ax1.set_title(
        f"{family_name} {btype_label} — Frequency Response Across Orders",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Magnitude Response (dB)")
    ax1.set_ylim(-80.0, 5.0)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Filtered FFT magnitude spectra for each order.
    ax2.plot(
        f_plot,
        m_before,
        color="#9ca3af",
        linewidth=0.8,
        linestyle=":",
        label="Original",
    )
    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        red = res["metrics"]["reduction_pct"]
        red_str = f"{red:.2f}%" if red is not None else "N/A"
        ax2.plot(
            f_plot,
            res["mag_after"][sl],
            color=color,
            linewidth=1.0,
            label=f"Order {res['order']} ({red_str})",
        )

    if target_freq_hz is not None and 0.0 <= target_freq_hz <= freq_limit:
        ax1.axvline(target_freq_hz, color="#dc2626", linestyle="--", linewidth=0.9)
        ax2.axvline(
            target_freq_hz,
            color="#dc2626",
            linestyle="--",
            linewidth=0.9,
            label=f"Target: {target_freq_hz:.1f} Hz",
        )

    ax2.set_title(
        "Filtered FFT Magnitude Spectrum Across Orders", fontsize=11, fontweight="bold"
    )
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.grid(True, alpha=0.3)

    ax1.legend(loc="lower right", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig
