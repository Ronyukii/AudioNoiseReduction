"""Matplotlib plotting helpers for CSC567 Audio Noise Reduction."""

from __future__ import annotations

import math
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

    bins = max(1, max_points // 2)
    step = max(2, math.ceil(n / bins))
    num_full = n // step
    trimmed_len = num_full * step
    remainder = n - trimmed_len

    reshaped = samples[:trimmed_len].reshape(num_full, step)
    mins = reshaped.min(axis=1)
    maxs = reshaped.max(axis=1)
    bin_centers = (np.arange(num_full, dtype=np.float64) + 0.5) * (
        step / float(sample_rate)
    )

    if remainder > 0:
        tail = samples[trimmed_len:]
        mins = np.append(mins, float(tail.min()))
        maxs = np.append(maxs, float(tail.max()))
        tail_center = (trimmed_len + 0.5 * remainder) / float(sample_rate)
        bin_centers = np.append(bin_centers, tail_center)

    # Interleave min/max envelope per bin so peaks (including tail samples) are preserved.
    envelope = np.empty(mins.size * 2, dtype=np.float64)
    envelope[0::2] = mins
    envelope[1::2] = maxs
    times = np.repeat(bin_centers, 2)
    return times, envelope


def _freq_slice(
    freqs: np.ndarray, max_freq_hz: float | None
) -> tuple[np.ndarray, slice]:
    """Return frequency slice up to max_freq_hz (or full Nyquist if <= 0)."""
    if (
        max_freq_hz is None
        or not np.isfinite(max_freq_hz)
        or max_freq_hz <= 0.0
        or max_freq_hz >= freqs[-1]
    ):
        return freqs, slice(None)
    mask = freqs <= max_freq_hz
    end_idx = int(np.count_nonzero(mask))
    end_idx = max(end_idx, min(2, freqs.shape[0]))
    return freqs[:end_idx], slice(0, end_idx)


def _out_of_range_target_note(
    target_freq_hz: float | None, freq_limit: float
) -> str | None:
    """Return annotation text when target frequency exceeds the displayed frequency range."""
    if (
        target_freq_hz is not None
        and np.isfinite(target_freq_hz)
        and target_freq_hz > freq_limit
    ):
        return f"Target {target_freq_hz:.1f} Hz > plot max ({freq_limit:.0f} Hz)"
    return None


def _compute_fft_ymax(
    m_before: np.ndarray, after_arrays: list[np.ndarray]
) -> float:
    """Compute y-axis upper limit covering original and all filtered spectra."""
    peak = float(np.max(m_before)) if m_before.size else 0.0
    for arr in after_arrays:
        if arr.size:
            peak = max(peak, float(np.max(arr)))
    return max(peak, 1e-9) * 1.12


def _grid_shape(n_results: int) -> tuple[int, int, float]:
    """Return (nrows, ncols, fig_height) for multi-family comparison grids."""
    if n_results == 1:
        return 1, 1, 4.0
    if n_results == 2:
        return 1, 2, 4.0
    if n_results <= 4:
        return 2, 2, 6.5
    nrows = math.ceil(n_results / 2)
    return nrows, 2, 3.0 * nrows + 0.8


def plot_original_overview(
    audio: AudioData,
    freqs: np.ndarray,
    mag: np.ndarray,
    max_freq_hz: float | None = 500.0,
) -> Figure:
    """Create a two-panel overview (time waveform + FFT spectrum) for uploaded audio."""
    t_orig, y_orig = _downsample_for_plot(audio.samples, audio.sample_rate)
    f_plot, sl = _freq_slice(freqs, max_freq_hz)
    m_plot = mag[sl]
    freq_limit = float(f_plot[-1]) if f_plot.size else 0.0
    ymax = _compute_fft_ymax(m_plot, [])

    fig = Figure(figsize=(9, 5.5), dpi=110)
    ax1, ax2 = fig.subplots(2, 1)

    ax1.plot(t_orig, y_orig, color="#2563eb", linewidth=0.6)
    ax1.set_title(
        f"Original Time-Domain Waveform ({audio.filename})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)

    ax2.plot(f_plot, m_plot, color="#dc2626", linewidth=0.9)
    ax2.set_title(
        "Original Single-Sided FFT Magnitude Spectrum",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.set_ylim(0.0, ymax)
    ax2.grid(True, alpha=0.3)

    if m_plot.size > 1:
        peak_idx = 1 + int(np.argmax(m_plot[1:]))
        peak_freq = float(f_plot[peak_idx])
        peak_mag = float(m_plot[peak_idx])
        if np.isfinite(peak_mag) and peak_mag > 1e-9:
            ax2.plot(peak_freq, peak_mag, marker="o", markersize=4, color="#991b1b")
            align_left = peak_freq <= 0.7 * freq_limit
            ax2.annotate(
                f"Peak: {peak_freq:.1f} Hz ({peak_mag:.4f})",
                xy=(peak_freq, peak_mag),
                xytext=(8, -2) if align_left else (-8, -2),
                textcoords="offset points",
                ha="left" if align_left else "right",
                va="top",
                fontsize=8,
                color="#7f1d1d",
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "#fef2f2",
                    "edgecolor": "#fecaca",
                    "alpha": 0.9,
                },
            )

    fig.tight_layout()
    return fig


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
    freq_limit = float(f_plot[-1])

    ymax = _compute_fft_ymax(m_before, [m_after])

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

    out_of_range_note = _out_of_range_target_note(target_freq_hz, freq_limit)
    if (
        target_freq_hz is not None
        and np.isfinite(target_freq_hz)
        and 0.0 <= target_freq_hz <= freq_limit
    ):
        for ax in (ax1, ax2):
            ax.axvline(
                target_freq_hz,
                color="#4b5563",
                linestyle="--",
                linewidth=1.0,
                label=f"Target: {target_freq_hz:.1f} Hz",
            )
            ax.legend(loc="upper right", fontsize=8)
    elif out_of_range_note is not None:
        ax1.text(
            0.99,
            0.94,
            out_of_range_note,
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#4b5563",
            style="italic",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#f9fafb",
                "edgecolor": "#d1d5db",
                "alpha": 0.9,
            },
        )

    fig.tight_layout()
    return fig


def plot_four_families_fft(
    freqs: np.ndarray,
    mag_before: np.ndarray,
    results: list[dict[str, Any]],
    target_freq_hz: float | None = None,
    max_freq_hz: float | None = 500.0,
) -> Figure:
    """Plot a grid comparing original vs filtered FFT spectra for the filter families."""
    n_results = len(results)
    if n_results == 0:
        fig = Figure(figsize=(10, 4.0), dpi=110)
        ax = fig.subplots(1, 1)
        ax.text(
            0.5,
            0.5,
            "No filter comparison results to display.",
            ha="center",
            va="center",
            fontsize=11,
            color="#6b7280",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    f_plot, sl = _freq_slice(freqs, max_freq_hz)
    m_before = mag_before[sl]
    freq_limit = float(f_plot[-1])
    after_slices = [res["mag_after"][sl] for res in results]
    ymax = _compute_fft_ymax(m_before, after_slices)

    nrows, ncols, fig_height = _grid_shape(n_results)

    fig = Figure(figsize=(10, fig_height), dpi=110)
    axes_grid = np.atleast_2d(fig.subplots(nrows, ncols, sharex=True, sharey=True))
    axes = axes_grid.ravel()
    colors = ["#2563eb", "#7c3aed", "#0891b2", "#059669"]

    show_target_line = (
        target_freq_hz is not None
        and np.isfinite(target_freq_hz)
        and 0.0 <= target_freq_hz <= freq_limit
    )
    out_of_range_note = _out_of_range_target_note(target_freq_hz, freq_limit)

    for idx, (ax, res, m_after) in enumerate(zip(axes, results, after_slices)):
        color = colors[idx % len(colors)]
        red = res["metrics"]["reduction_pct"]
        red_str = f"{red:.2f}%" if red is not None else "N/A"
        ax.plot(f_plot, m_before, color="#9ca3af", linewidth=0.8, label="Original")
        ax.plot(f_plot, m_after, color=color, linewidth=1.0, label="Filtered")
        if show_target_line and target_freq_hz is not None:
            ax.axvline(target_freq_hz, color="#dc2626", linestyle="--", linewidth=0.9)
        ax.set_title(
            f"{res['family']} (Reduction: {red_str})", fontsize=10, fontweight="bold"
        )
        ax.set_ylim(0.0, ymax)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    for ax in axes[n_results:]:
        ax.set_visible(False)

    for col in range(ncols):
        for row in range(nrows - 1, -1, -1):
            idx = row * ncols + col
            if idx < n_results:
                axes[idx].set_xlabel("Frequency (Hz)")
                axes[idx].tick_params(labelbottom=True)
                break

    for row in range(nrows):
        if row * ncols < n_results:
            axes[row * ncols].set_ylabel("Magnitude")

    fig.suptitle(
        "Comparison of Four Digital Filter Families (FFT Magnitude Spectrum)"
        if n_results == 4
        else f"Comparison of {n_results} Digital Filter Families (FFT Magnitude Spectrum)",
        fontsize=12,
        fontweight="bold",
    )
    if out_of_range_note is not None:
        fig.text(
            0.5,
            0.945 if nrows <= 2 else 0.96,
            out_of_range_note,
            ha="center",
            va="top",
            fontsize=8.5,
            color="#4b5563",
            style="italic",
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92 if nrows <= 2 else 0.94))
    else:
        fig.tight_layout()
    return fig


def plot_four_families_waveforms(
    audio: AudioData,
    results: list[dict[str, Any]],
) -> Figure:
    """Plot a grid comparing original vs filtered time-domain waveforms for filter families."""
    n_results = len(results)
    if n_results == 0:
        fig = Figure(figsize=(10, 4.0), dpi=110)
        ax = fig.subplots(1, 1)
        ax.text(
            0.5,
            0.5,
            "No filter comparison results to display.",
            ha="center",
            va="center",
            fontsize=11,
            color="#6b7280",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    t_orig, y_orig = _downsample_for_plot(audio.samples, audio.sample_rate)
    nrows, ncols, fig_height = _grid_shape(n_results)

    fig = Figure(figsize=(10, fig_height), dpi=110)
    axes_grid = np.atleast_2d(fig.subplots(nrows, ncols, sharex=True, sharey=True))
    axes = axes_grid.ravel()
    colors = ["#2563eb", "#7c3aed", "#0891b2", "#059669"]

    for idx, (ax, res) in enumerate(zip(axes, results)):
        color = colors[idx % len(colors)]
        t_filt, y_filt = _downsample_for_plot(res["filtered"], audio.sample_rate)
        red = res["metrics"]["reduction_pct"]
        red_str = f"{red:.2f}%" if red is not None else "N/A"
        ax.plot(t_orig, y_orig, color="#9ca3af", linewidth=0.7, label="Original")
        ax.plot(t_filt, y_filt, color=color, linewidth=0.7, label="Filtered")
        ax.set_title(
            f"{res['family']} (Reduction: {red_str})", fontsize=10, fontweight="bold"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    for ax in axes[n_results:]:
        ax.set_visible(False)

    for col in range(ncols):
        for row in range(nrows - 1, -1, -1):
            idx = row * ncols + col
            if idx < n_results:
                axes[idx].set_xlabel("Time (seconds)")
                axes[idx].tick_params(labelbottom=True)
                break

    for row in range(nrows):
        if row * ncols < n_results:
            axes[row * ncols].set_ylabel("Amplitude")

    fig.suptitle(
        "Comparison of Four Digital Filter Families (Time-Domain Waveform)"
        if n_results == 4
        else f"Comparison of {n_results} Digital Filter Families (Time-Domain Waveform)",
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
    """Plot effective zero-phase magnitude response (dB) and filtered FFT spectra across orders."""
    if not results:
        fig = Figure(figsize=(9.5, 4.0), dpi=110)
        ax = fig.subplots(1, 1)
        ax.text(
            0.5,
            0.5,
            "No order experiment results to display.",
            ha="center",
            va="center",
            fontsize=11,
            color="#6b7280",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    f_plot, sl = _freq_slice(freqs, max_freq_hz)
    m_before = mag_before[sl]
    freq_limit = float(f_plot[-1])

    fig = Figure(figsize=(9.5, 6), dpi=110)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    palette = ["#2563eb", "#d97706", "#059669", "#7c3aed"]

    # Panel 1: Effective zero-phase SOS magnitude response (|H(f)|^2 from sosfiltfilt).
    w_hz = np.linspace(0.0, freq_limit, 2000)
    max_db = -np.inf
    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        _, h = signal.sosfreqz(res["sos"], worN=w_hz, fs=sample_rate)
        mag_db = 40.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        if mag_db.size:
            max_db = max(max_db, float(np.max(mag_db)))
        ax1.plot(
            w_hz,
            mag_db,
            color=color,
            linewidth=1.3,
            label=f"Order {res['order']}",
        )

    family_name = results[0]["params"]["family"]
    btype_label = results[0]["params"]["filter_type_key"]
    raw_rs = results[0]["params"].get("rs_db", 40.0)
    rs_db = (
        float(raw_rs)
        if raw_rs is not None and np.isfinite(raw_rs) and float(raw_rs) > 0.0
        else 40.0
    )
    if family_name in ("Chebyshev II", "Elliptic"):
        y_bottom = -min(140.0, max(80.0, 2.0 * rs_db + 20.0))
    else:
        y_bottom = -100.0
    y_top = max(6.0, max_db + 2.0) if np.isfinite(max_db) else 6.0

    ax1.set_title(
        f"{family_name} {btype_label} — Effective Zero-Phase (sosfiltfilt) Response Across Orders",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Effective Magnitude Response (dB, |H|²)")
    ax1.set_ylim(y_bottom, y_top)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Filtered FFT magnitude spectra for each order.
    after_slices = [res["mag_after"][sl] for res in results]
    ymax = _compute_fft_ymax(m_before, after_slices)

    ax2.plot(
        f_plot,
        m_before,
        color="#9ca3af",
        linewidth=0.8,
        linestyle=":",
        label="Original",
    )
    for idx, (res, m_after) in enumerate(zip(results, after_slices)):
        color = palette[idx % len(palette)]
        red = res["metrics"]["reduction_pct"]
        red_str = f"{red:.2f}%" if red is not None else "N/A"
        ax2.plot(
            f_plot,
            m_after,
            color=color,
            linewidth=1.0,
            label=f"Order {res['order']} ({red_str})",
        )

    out_of_range_note = _out_of_range_target_note(target_freq_hz, freq_limit)
    if (
        target_freq_hz is not None
        and np.isfinite(target_freq_hz)
        and 0.0 <= target_freq_hz <= freq_limit
    ):
        ax1.axvline(target_freq_hz, color="#dc2626", linestyle="--", linewidth=0.9)
        ax2.axvline(
            target_freq_hz,
            color="#dc2626",
            linestyle="--",
            linewidth=0.9,
            label=f"Target: {target_freq_hz:.1f} Hz",
        )
    elif out_of_range_note is not None:
        fig.text(
            0.985,
            0.985,
            out_of_range_note,
            ha="right",
            va="top",
            fontsize=8,
            color="#4b5563",
            style="italic",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#f9fafb",
                "edgecolor": "#d1d5db",
                "alpha": 0.9,
            },
        )

    ax2.set_title(
        "Filtered FFT Magnitude Spectrum Across Orders", fontsize=11, fontweight="bold"
    )
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.set_ylim(0.0, ymax)
    ax2.grid(True, alpha=0.3)

    ax1.legend(loc="lower right", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    if out_of_range_note is not None:
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    else:
        fig.tight_layout()
    return fig
