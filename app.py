"""Gradio GUI application for CSC567 Audio Noise Reduction Using Digital Filters."""

from __future__ import annotations

import argparse
import math
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from dsp import (
    FILTER_FAMILIES,
    FILTER_TYPES,
    MAX_ORDER,
    MIN_ORDER,
    AudioData,
    analyze_output_level,
    apply_filter,
    compare_all_families,
    compute_single_sided_fft,
    format_audio_metadata,
    format_ripple_attenuation,
    load_wav,
    make_output_filename,
    measure_noise_reduction,
    run_order_experiment,
    safe_stem,
    save_wav,
)
from generate_sample_wav import generate_demo_wav
from plotting import (
    plot_fft_comparison,
    plot_four_families_fft,
    plot_four_families_waveforms,
    plot_order_experiment,
    plot_original_overview,
    plot_waveforms,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"

NORMALIZE_CHECKBOX_LABEL = (
    "Peak-normalize output if clipping occurs (off = preserve exact magnitudes)"
)

COMPARE_TABLE_HEADERS: list[str] = [
    "Filter Family",
    "Filter Type",
    "Cutoff(s) Hz",
    "Order",
    "Ripple / Attenuation",
    "Measured Freq (Hz)",
    "M_before",
    "M_after",
    "Reduction (%)",
    "Attenuation (dB)",
    "Passband Preserved (%)",
    "Peak / Clipping",
]

ORDER_TABLE_HEADERS: list[str] = [
    "Filter Family",
    "Order",
    "Cutoff(s) Hz",
    "Measured Freq (Hz)",
    "M_before",
    "M_after",
    "Reduction (%)",
    "Attenuation (dB)",
    "Passband Preserved (%)",
    "Peak / Clipping",
]


@dataclass
class FilterControlGroup:
    """Reusable set of filter configuration inputs for a Gradio tab."""

    family: gr.Dropdown | None
    filter_type: gr.Dropdown
    order: gr.Number | None
    orders: tuple[gr.Number, gr.Number, gr.Number] | None
    cutoff1: gr.Number
    cutoff2: gr.Number
    rp: gr.Number
    rs: gr.Number
    target_freq: gr.Number
    max_freq: gr.Number
    normalize: gr.Checkbox


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _extract_filepath(file_obj: Any) -> str | None:
    """Handle either a string/Path or a Gradio file object."""
    if file_obj is None:
        return None
    if isinstance(file_obj, (str, Path)):
        return str(file_obj)
    return getattr(file_obj, "name", None)


def _file_signature(filepath: str) -> tuple[str, int, int] | None:
    """Return a lightweight (resolved path, mtime_ns, size) signature for cache validation."""
    try:
        resolved = Path(filepath).resolve()
        stat = resolved.stat()
        return (str(resolved), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def _state_matches_filepath(
    audio_state: dict[str, Any] | None, filepath: str
) -> bool:
    """Return True if cached audio_state corresponds to the exact current file on disk."""
    if not isinstance(audio_state, dict):
        return False
    required_keys = ("filepath", "audio", "freqs", "mag_before")
    if not all(k in audio_state for k in required_keys):
        return False
    cached_path = audio_state.get("filepath")
    if not cached_path:
        return False
    sig_now = _file_signature(filepath)
    sig_cached = audio_state.get("file_sig")
    if sig_now is not None and sig_cached is not None:
        return sig_now == sig_cached
    return str(cached_path) == str(filepath)


def _resolve_audio_and_fft(
    file_obj: Any, audio_state: dict[str, Any] | None = None
) -> tuple[AudioData, np.ndarray, np.ndarray]:
    """Load WAV and FFT from session state when unchanged, else compute from disk."""
    filepath = _extract_filepath(file_obj)
    if not filepath:
        raise ValueError("Please upload a .wav audio file or load the demo WAV first.")
    if _state_matches_filepath(audio_state, filepath):
        assert audio_state is not None
        return audio_state["audio"], audio_state["freqs"], audio_state["mag_before"]
    audio = load_wav(filepath)
    freqs, mag_before = compute_single_sided_fft(audio.samples, audio.sample_rate)
    return audio, freqs, mag_before


def _effective_cutoff2(filter_type_key: str, cutoff2_hz: float | None) -> float | None:
    """Return cutoff2 only for two-cutoff filter types (band-pass / band-stop)."""
    if FILTER_TYPES.get(filter_type_key) in ("bandpass", "bandstop"):
        return cutoff2_hz
    return None


def _sanitize_max_freq(max_freq_hz: Any) -> float | None:
    """Parse plot max frequency; return None for full Nyquist when <= 0 or omitted."""
    if max_freq_hz is None or _is_bool(max_freq_hz):
        return None
    try:
        val = float(max_freq_hz)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 0.0:
        return None
    return val


def _format_freq_token(val: Any) -> str:
    try:
        if val is not None and not _is_bool(val):
            num = float(val)
            if np.isfinite(num):
                return f"{num:g}".replace(".", "p").replace("-", "m")
    except (TypeError, ValueError):
        pass
    return "x"


def _make_run_suffix(
    filter_type_key: str, cutoff1_hz: Any, cutoff2_hz: Any
) -> str:
    """Generate a collision-free suffix combining cutoff slug and a short hex token."""
    btype = FILTER_TYPES.get(filter_type_key, "")
    c1 = _format_freq_token(cutoff1_hz)
    token = secrets.token_hex(3)
    if btype in ("bandpass", "bandstop"):
        c2 = _format_freq_token(cutoff2_hz)
        return f"{c1}-{c2}hz_{token}"
    return f"{c1}hz_{token}"


def _format_reduction(pct: float | None) -> str:
    return f"{pct:.2f}%" if pct is not None else "N/A (M_before = 0)"


def _format_attenuation_db(att_db: float | None) -> str:
    if att_db is None:
        return "N/A"
    if math.isinf(att_db):
        return "∞ dB" if att_db > 0 else "-∞ dB"
    return f"{att_db:.2f} dB"


def _format_passband_pct(pct: float | None) -> str:
    return f"{pct:.2f}%" if pct is not None else "N/A"


def _format_level_cell(level_info: dict[str, Any]) -> str:
    peak = float(level_info["peak"])
    if not level_info["would_clip"]:
        return f"{peak:.4f} (OK)"
    if level_info["normalized"]:
        return f"{peak:.4f} (Normalized, {level_info['gain_factor']:.4f}x)"
    return f"{peak:.4f} (Clipped {level_info['clipped_pct']:.2f}%)"


def _format_level_notice(label: str, level_info: dict[str, Any]) -> str | None:
    if not level_info["would_clip"]:
        return None
    peak = float(level_info["peak"])
    if level_info["normalized"]:
        return (
            f"{label}: peak {peak:.4f} exceeded 1.0; peak-normalized WAV with gain "
            f"{level_info['gain_factor']:.4f}x."
        )
    return (
        f"{label}: peak {peak:.4f} exceeds [-1, 1] ({level_info['clipped_pct']:.2f}% "
        f"samples clipped in 16-bit WAV). Enable peak normalization to avoid clipping."
    )


def _max_freq_notice(
    target_freq_hz: float, max_freq_hz: float | None
) -> str | None:
    clean_max = _sanitize_max_freq(max_freq_hz)
    if clean_max is not None and np.isfinite(target_freq_hz) and target_freq_hz > clean_max:
        return (
            f"**Plot Range Notice:** Target noise frequency ({target_freq_hz:.1f} Hz) is above "
            f"the spectrum plot max frequency ({clean_max:.0f} Hz). Raise the plot max frequency "
            f"or set it to `0` to display up to Nyquist."
        )
    return None


def _compose_status(base_md: str, notices: list[str | None]) -> str:
    parts = [base_md]
    for note in notices:
        if note:
            parts.append(note)
    return "\n\n".join(parts)


def _cutoff2_update(filter_type_key: str) -> dict[str, Any]:
    needs_c2 = FILTER_TYPES.get(filter_type_key) in ("bandpass", "bandstop")
    return gr.update(visible=needs_c2, interactive=needs_c2)


def _ripple_updates(family: str) -> tuple[dict[str, Any], dict[str, Any]]:
    needs_rp = family in ("Chebyshev I", "Elliptic")
    needs_rs = family in ("Chebyshev II", "Elliptic")
    return (
        gr.update(visible=needs_rp, interactive=needs_rp),
        gr.update(visible=needs_rs, interactive=needs_rs),
    )


def _create_filter_controls(
    *,
    layout: str,
    include_family: bool = True,
    include_order: bool = True,
    include_three_orders: bool = False,
    dynamic_ripple: bool = True,
) -> FilterControlGroup:
    """Create and wire filter parameter controls without duplicating component definitions."""
    filter_type_choices = list(FILTER_TYPES.keys())
    default_family = "Butterworth"
    default_type = "Band-stop (BSF)"
    init_c2_visible = FILTER_TYPES[default_type] in ("bandpass", "bandstop")
    init_rp_visible = (not dynamic_ripple) or (default_family in ("Chebyshev I", "Elliptic"))
    init_rs_visible = (not dynamic_ripple) or (default_family in ("Chebyshev II", "Elliptic"))

    family_dd: gr.Dropdown | None = None
    order_num: gr.Number | None = None
    orders_tuple: tuple[gr.Number, gr.Number, gr.Number] | None = None

    if layout == "sidebar":
        if include_family:
            family_dd = gr.Dropdown(
                choices=FILTER_FAMILIES,
                value=default_family,
                label="Filter Family",
            )
        filter_type_dd = gr.Dropdown(
            choices=filter_type_choices,
            value=default_type,
            label="Filter Type",
        )
        if include_order:
            order_num = gr.Number(
                value=4,
                precision=0,
                minimum=MIN_ORDER,
                maximum=MAX_ORDER,
                label=f"Filter Order ({MIN_ORDER}–{MAX_ORDER})",
            )
        cutoff1_num = gr.Number(
            value=45.0,
            label="Low / Cutoff Frequency (Hz)",
        )
        cutoff2_num = gr.Number(
            value=55.0,
            label="High Cutoff Frequency (Hz)",
            info="Used for Band-pass and Band-stop filters",
            visible=init_c2_visible,
            interactive=init_c2_visible,
        )
        rp_num = gr.Number(
            value=1.0,
            label="Passband Ripple rp (dB)",
            info="Chebyshev I & Elliptic",
            visible=init_rp_visible,
            interactive=init_rp_visible,
        )
        rs_num = gr.Number(
            value=40.0,
            label="Stopband Attenuation rs (dB)",
            info="Chebyshev II & Elliptic",
            visible=init_rs_visible,
            interactive=init_rs_visible,
        )
        target_freq_num = gr.Number(
            value=50.0,
            label="Target Noise Frequency to Measure (Hz)",
        )
        max_freq_num = gr.Number(
            value=500.0,
            label="Spectrum Plot Max Frequency (Hz, 0 = Full Nyquist)",
        )
        normalize_cb = gr.Checkbox(
            value=False,
            label=NORMALIZE_CHECKBOX_LABEL,
        )
    else:
        with gr.Row():
            if include_family:
                family_dd = gr.Dropdown(
                    choices=FILTER_FAMILIES,
                    value=default_family,
                    label="Filter Family",
                )
            filter_type_dd = gr.Dropdown(
                choices=filter_type_choices,
                value=default_type,
                label="Filter Type",
            )
            if include_order:
                order_num = gr.Number(
                    value=4,
                    precision=0,
                    minimum=MIN_ORDER,
                    maximum=MAX_ORDER,
                    label=f"Filter Order ({MIN_ORDER}–{MAX_ORDER})",
                )
            if include_three_orders:
                ord1 = gr.Number(
                    value=2,
                    precision=0,
                    minimum=MIN_ORDER,
                    maximum=MAX_ORDER,
                    label="Order 1",
                )
                ord2 = gr.Number(
                    value=4,
                    precision=0,
                    minimum=MIN_ORDER,
                    maximum=MAX_ORDER,
                    label="Order 2",
                )
                ord3 = gr.Number(
                    value=6,
                    precision=0,
                    minimum=MIN_ORDER,
                    maximum=MAX_ORDER,
                    label="Order 3",
                )
                orders_tuple = (ord1, ord2, ord3)
            if not include_three_orders:
                cutoff1_num = gr.Number(value=45.0, label="Low / Cutoff (Hz)")
                cutoff2_num = gr.Number(
                    value=55.0,
                    label="High Cutoff (Hz)",
                    visible=init_c2_visible,
                    interactive=init_c2_visible,
                )

        with gr.Row():
            if include_three_orders:
                cutoff1_num = gr.Number(value=45.0, label="Low / Cutoff (Hz)")
                cutoff2_num = gr.Number(
                    value=55.0,
                    label="High Cutoff (Hz)",
                    visible=init_c2_visible,
                    interactive=init_c2_visible,
                )
            rp_num = gr.Number(
                value=1.0,
                label="Passband Ripple rp (dB)",
                visible=init_rp_visible,
                interactive=init_rp_visible,
            )
            rs_num = gr.Number(
                value=40.0,
                label="Stopband Attenuation rs (dB)",
                visible=init_rs_visible,
                interactive=init_rs_visible,
            )
            target_freq_num = gr.Number(
                value=50.0,
                label="Target Noise Frequency (Hz)",
            )
            max_freq_num = gr.Number(
                value=500.0,
                label="Plot Max Frequency (Hz, 0 = Full Nyquist)",
            )

        normalize_cb = gr.Checkbox(
            value=False,
            label=NORMALIZE_CHECKBOX_LABEL,
        )

    filter_type_dd.change(
        fn=_cutoff2_update,
        inputs=[filter_type_dd],
        outputs=[cutoff2_num],
    )
    if family_dd is not None and dynamic_ripple:
        family_dd.change(
            fn=_ripple_updates,
            inputs=[family_dd],
            outputs=[rp_num, rs_num],
        )

    return FilterControlGroup(
        family=family_dd,
        filter_type=filter_type_dd,
        order=order_num,
        orders=orders_tuple,
        cutoff1=cutoff1_num,
        cutoff2=cutoff2_num,
        rp=rp_num,
        rs=rs_num,
        target_freq=target_freq_num,
        max_freq=max_freq_num,
        normalize=normalize_cb,
    )


def _channel_conversion_note(audio: AudioData) -> str:
    """Format an upload status suffix describing mono conversion when applicable."""
    if not audio.converted_to_mono:
        return ""
    if audio.original_channels == 2:
        return " (Stereo converted to mono)"
    return f" ({audio.original_channels}-channel converted to mono)"


def on_file_upload(
    file_obj: Any,
    overview_max_freq_hz: float = 500.0,
    audio_state: dict[str, Any] | None = None,
) -> tuple[str, str, str | None, Any, dict[str, Any] | None]:
    """Validate uploaded WAV, cache audio+FFT in state, and render original overview plot."""
    filepath = _extract_filepath(file_obj)
    if not filepath:
        return (
            "### Audio Metadata (Report Table 2.1)\n"
            "Upload a `.wav` audio file (30–60 seconds recommended) or click **Load 30s Demo WAV (50 Hz Hum)** to inspect metadata and start filtering.",
            "**Status:** Waiting for WAV file upload.",
            None,
            None,
            None,
        )

    clean_max_freq = _sanitize_max_freq(overview_max_freq_hz)

    if _state_matches_filepath(audio_state, filepath):
        assert audio_state is not None
        audio: AudioData = audio_state["audio"]
        freqs: np.ndarray = audio_state["freqs"]
        mag_before: np.ndarray = audio_state["mag_before"]
        saved_mono = audio_state.get("mono_playback_path")
        if not saved_mono or not Path(saved_mono).is_file():
            mono_path = (
                OUTPUTS_DIR / f"_loaded_{safe_stem(audio.filename)}_{secrets.token_hex(3)}.wav"
            )
            saved_mono = save_wav(mono_path, audio.sample_rate, audio.samples)
            audio_state = {**audio_state, "mono_playback_path": saved_mono}
        overview_fig = plot_original_overview(
            audio, freqs, mag_before, max_freq_hz=clean_max_freq
        )
        note = _channel_conversion_note(audio)
        return (
            format_audio_metadata(audio),
            f"**Status:** Loaded `{audio.filename}` ({audio.duration_sec:.2f} s @ {audio.sample_rate:,} Hz){note}.",
            saved_mono,
            overview_fig,
            audio_state,
        )

    try:
        audio = load_wav(filepath)
        freqs, mag_before = compute_single_sided_fft(audio.samples, audio.sample_rate)
    except ValueError as exc:
        return (
            "### Audio Metadata (Report Table 2.1)\nNo valid WAV loaded.",
            f"**Input Error:** {exc}",
            None,
            None,
            None,
        )
    except Exception as exc:
        return (
            "### Audio Metadata (Report Table 2.1)\nNo valid WAV loaded.",
            f"**Unexpected Error:** {exc}",
            None,
            None,
            None,
        )

    mono_path = OUTPUTS_DIR / f"_loaded_{safe_stem(audio.filename)}_{secrets.token_hex(3)}.wav"
    saved_mono = save_wav(mono_path, audio.sample_rate, audio.samples)
    overview_fig = plot_original_overview(
        audio, freqs, mag_before, max_freq_hz=clean_max_freq
    )
    new_state: dict[str, Any] = {
        "filepath": filepath,
        "file_sig": _file_signature(filepath),
        "audio": audio,
        "freqs": freqs,
        "mag_before": mag_before,
        "mono_playback_path": saved_mono,
    }
    note = _channel_conversion_note(audio)
    return (
        format_audio_metadata(audio),
        f"**Status:** Loaded `{audio.filename}` ({audio.duration_sec:.2f} s @ {audio.sample_rate:,} Hz){note}.",
        saved_mono,
        overview_fig,
        new_state,
    )


def load_demo_wav(
    overview_max_freq_hz: float = 500.0,
) -> tuple[str | None, str, str, str | None, Any, dict[str, Any] | None]:
    """Generate the built-in 30s synthetic 50 Hz hum demo WAV and load it into the app."""
    try:
        demo_path = generate_demo_wav(
            output_path=OUTPUTS_DIR / "demo_noisy_50hz_30s.wav",
            duration_sec=30.0,
            sample_rate=16000,
            noise_freq_hz=50.0,
        )
    except Exception as exc:
        return (
            None,
            "### Audio Metadata (Report Table 2.1)\nFailed to generate demo WAV.",
            f"**Demo Generation Error:** {exc}",
            None,
            None,
            None,
        )

    demo_str = str(demo_path)
    metadata_md, status_md, saved_mono, overview_fig, state = on_file_upload(
        demo_str,
        overview_max_freq_hz=overview_max_freq_hz,
        audio_state=None,
    )
    if state is not None:
        status_md = (
            f"**Status:** Loaded built-in 30s demo WAV (`{demo_path.name}`, 50 Hz mains hum "
            f"@ 16,000 Hz). Inspect the FFT noise peak below, then apply a filter."
        )
    return demo_str, metadata_md, status_md, saved_mono, overview_fig, state


def update_overview_plot(
    overview_max_freq_hz: float,
    audio_state: dict[str, Any] | None,
) -> Any:
    """Refresh the original signal overview spectrum when the user adjusts max frequency."""
    if not isinstance(audio_state, dict) or "audio" not in audio_state:
        return None
    clean_max_freq = _sanitize_max_freq(overview_max_freq_hz)
    return plot_original_overview(
        audio_state["audio"],
        audio_state["freqs"],
        audio_state["mag_before"],
        max_freq_hz=clean_max_freq,
    )


def run_single_filter(
    file_obj: Any,
    family: str,
    filter_type_key: str,
    order: float,
    cutoff1_hz: float,
    cutoff2_hz: float | None,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    max_freq_hz: float,
    normalize_output: bool = False,
    audio_state: dict[str, Any] | None = None,
) -> tuple[str, Any, Any, str, str | None, str | None]:
    """Apply a single chosen digital filter and return plots, metrics, and WAV output."""
    try:
        audio, freqs, mag_before = _resolve_audio_and_fft(file_obj, audio_state)
        eff_c2 = _effective_cutoff2(filter_type_key, cutoff2_hz)
        filtered, _, params = apply_filter(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            order=order,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=eff_c2,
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
        norm_flag = bool(normalize_output)
        level_info = analyze_output_level(filtered, normalize=norm_flag)

        run_suffix = _make_run_suffix(
            params["filter_type_key"], params["cutoff1_hz"], params["cutoff2_hz"]
        )
        out_name = make_output_filename(
            audio.filename,
            params["family"],
            params["btype"],
            params["order"],
            suffix=run_suffix,
        )
        out_path = save_wav(
            OUTPUTS_DIR / out_name,
            audio.sample_rate,
            filtered,
            normalize=norm_flag,
        )

        clean_max_freq = _sanitize_max_freq(max_freq_hz)
        title_suffix = f"{params['family']}, {params['filter_type_key']}, Order {params['order']}"
        wave_fig = plot_waveforms(audio, filtered, title_suffix=title_suffix)
        fft_fig = plot_fft_comparison(
            freqs=freqs,
            mag_before=mag_before,
            mag_after=mag_after,
            target_freq_hz=metrics["measured_freq_hz"],
            max_freq_hz=clean_max_freq,
            title_suffix=title_suffix,
        )

        ripple_str = format_ripple_attenuation(
            params["family"], params["rp_db"], params["rs_db"]
        )
        red_str = _format_reduction(metrics["reduction_pct"])
        att_str = _format_attenuation_db(metrics["attenuation_db"])
        bw_hz = metrics["bandwidth_hz"]
        band_red_str = _format_reduction(metrics["band_reduction_pct"])
        if metrics["band_attenuation_db"] is not None:
            band_red_str = f"{band_red_str} ({_format_attenuation_db(metrics['band_attenuation_db'])})"
        passband_str = _format_passband_pct(metrics["passband_preservation_pct"])
        level_str = _format_level_cell(level_info)

        summary_md = "\n".join(
            [
                "### Single-Filter Quantitative Summary",
                "| Parameter / Metric | Value |",
                "| :--- | :--- |",
                f"| **Filter Family** | {params['family']} |",
                f"| **Filter Type** | {params['filter_type_key']} |",
                f"| **Cutoff(s)** | {params['cutoff_label']} |",
                f"| **Order** | {params['order']} |",
                f"| **Ripple / Attenuation** | {ripple_str} |",
                f"| **Target Noise Frequency (Nearest Bin)** | {metrics['requested_freq_hz']:.2f} Hz ({metrics['measured_freq_hz']:.2f} Hz) |",
                f"| **Magnitude Before (M<sub>before</sub>)** | {metrics['m_before']:.6f} |",
                f"| **Magnitude After (M<sub>after</sub>)** | {metrics['m_after']:.6f} |",
                f"| **Magnitude Reduction (%)** | **{red_str}** |",
                f"| **Attenuation (dB)** | {att_str} |",
                f"| **Band-RMS Reduction (±{bw_hz:g} Hz)** | {band_red_str} |",
                f"| **Passband Preservation (%)** | {passband_str} |",
                f"| **Output Peak / Clipping** | {level_str} |",
            ]
        )

        base_status = (
            f"**Success:** Applied {params['family']} {params['filter_type_key']} "
            f"(Order {params['order']}, Cutoff {params['cutoff_label']}). "
            f"Saved `{out_name}`."
        )
        level_note = _format_level_notice(params["family"], level_info)
        if level_note:
            prefix = "**Peak Normalization Note:** " if level_info["normalized"] else "**Clipping Warning:** "
            level_note = prefix + level_note
        range_note = _max_freq_notice(metrics["requested_freq_hz"], clean_max_freq)
        status_md = _compose_status(base_status, [level_note, range_note])
        return status_md, wave_fig, fft_fig, summary_md, out_path, out_path

    except ValueError as exc:
        return f"**Validation Error:** {exc}", None, None, "", None, None
    except Exception as exc:
        return f"**Error:** {exc}", None, None, "", None, None


def run_compare_all(
    file_obj: Any,
    filter_type_key: str,
    order: float,
    cutoff1_hz: float,
    cutoff2_hz: float | None,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    max_freq_hz: float,
    normalize_output: bool = False,
    audio_state: dict[str, Any] | None = None,
) -> tuple[
    str,
    Any,
    Any,
    list[list[Any]],
    str | None,
    str | None,
    str | None,
    str | None,
    list[str],
]:
    """Run all 4 filter families with identical parameters for Report Tables 3.3 & 4.2."""
    try:
        audio, freqs, mag_before = _resolve_audio_and_fft(file_obj, audio_state)
        eff_c2 = _effective_cutoff2(filter_type_key, cutoff2_hz)
        norm_flag = bool(normalize_output)
        run_suffix = _make_run_suffix(filter_type_key, cutoff1_hz, eff_c2)

        freqs, mag_before, results = compare_all_families(
            audio=audio,
            filter_type_key=filter_type_key,
            order=order,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=eff_c2,
            rp_db=rp_db,
            rs_db=rs_db,
            target_freq_hz=target_freq_hz,
            output_dir=OUTPUTS_DIR,
            normalize_output=norm_flag,
            precomputed_fft=(freqs, mag_before),
            filename_suffix=run_suffix,
        )

        clean_max_freq = _sanitize_max_freq(max_freq_hz)
        wave_fig = plot_four_families_waveforms(audio, results)
        fft_fig = plot_four_families_fft(
            freqs=freqs,
            mag_before=mag_before,
            results=results,
            target_freq_hz=results[0]["metrics"]["measured_freq_hz"],
            max_freq_hz=clean_max_freq,
        )

        rows: list[list[Any]] = []
        wav_paths: list[str] = []
        clip_notes: list[str] = []
        for res in results:
            p = res["params"]
            m = res["metrics"]
            lvl = res["level_info"]
            rows.append(
                [
                    res["family"],
                    p["filter_type_key"],
                    p["cutoff_label"],
                    p["order"],
                    format_ripple_attenuation(res["family"], p["rp_db"], p["rs_db"]),
                    f"{m['measured_freq_hz']:.2f}",
                    f"{m['m_before']:.6f}",
                    f"{m['m_after']:.6f}",
                    _format_reduction(m["reduction_pct"]),
                    _format_attenuation_db(m["attenuation_db"]),
                    _format_passband_pct(m["passband_preservation_pct"]),
                    _format_level_cell(lvl),
                ]
            )
            wav_paths.append(res["wav_path"])
            note = _format_level_notice(res["family"], lvl)
            if note:
                clip_notes.append(note)

        base_status = (
            f"**Success:** Compared all 4 filter families using {results[0]['params']['filter_type_key']} "
            f"(Order {results[0]['params']['order']}, Cutoff {results[0]['params']['cutoff_label']}). "
            f"Exported 4 filtered WAV files below."
        )
        level_summary: str | None = None
        if clip_notes:
            prefix = "**Peak Normalization Note:** " if norm_flag else "**Clipping Warning:** "
            level_summary = prefix + " ".join(clip_notes)
        range_note = _max_freq_notice(
            results[0]["metrics"]["requested_freq_hz"], clean_max_freq
        )
        status_md = _compose_status(base_status, [level_summary, range_note])

        players: list[str | None] = [wav_paths[i] if i < len(wav_paths) else None for i in range(4)]
        return (
            status_md,
            wave_fig,
            fft_fig,
            rows,
            players[0],
            players[1],
            players[2],
            players[3],
            wav_paths,
        )

    except ValueError as exc:
        return f"**Validation Error:** {exc}", None, None, [], None, None, None, None, []
    except Exception as exc:
        return f"**Error:** {exc}", None, None, [], None, None, None, None, []


def run_order_exp(
    file_obj: Any,
    family: str,
    filter_type_key: str,
    order1: float,
    order2: float,
    order3: float,
    cutoff1_hz: float,
    cutoff2_hz: float | None,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    max_freq_hz: float,
    normalize_output: bool = False,
    audio_state: dict[str, Any] | None = None,
) -> tuple[str, Any, list[list[Any]], Any, Any, Any, list[str]]:
    """Run the 3-order comparison experiment for Report Sections 3.5 and 4.4."""
    empty_players = (
        gr.update(value=None, label="Order 1 Audio"),
        gr.update(value=None, label="Order 2 Audio"),
        gr.update(value=None, label="Order 3 Audio"),
    )
    try:
        audio, freqs, mag_before = _resolve_audio_and_fft(file_obj, audio_state)
        raw_orders = [order1, order2, order3]
        clean_orders: list[int] = []
        for val in raw_orders:
            if val is None or _is_bool(val):
                raise ValueError(f"All filter orders must be finite integers (got {val}).")
            try:
                val_f = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"All filter orders must be finite integers (got {val})."
                ) from exc
            if not np.isfinite(val_f) or val_f != int(val_f):
                raise ValueError(f"All filter orders must be finite integers (got {val}).")
            ord_int = int(val_f)
            if not (MIN_ORDER <= ord_int <= MAX_ORDER):
                raise ValueError(
                    f"Filter order must be between {MIN_ORDER} and {MAX_ORDER} (got {ord_int})."
                )
            clean_orders.append(ord_int)
        if len(set(clean_orders)) != len(clean_orders):
            raise ValueError(
                "All three filter orders must be distinct integers (e.g., 2, 4, 6)."
            )
        clean_orders.sort()

        eff_c2 = _effective_cutoff2(filter_type_key, cutoff2_hz)
        norm_flag = bool(normalize_output)
        run_suffix = _make_run_suffix(filter_type_key, cutoff1_hz, eff_c2)

        freqs, mag_before, results = run_order_experiment(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            orders=clean_orders,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=eff_c2,
            rp_db=rp_db,
            rs_db=rs_db,
            target_freq_hz=target_freq_hz,
            normalize_output=norm_flag,
            precomputed_fft=(freqs, mag_before),
            output_dir=OUTPUTS_DIR,
            filename_suffix=run_suffix,
        )

        clean_max_freq = _sanitize_max_freq(max_freq_hz)
        fig = plot_order_experiment(
            freqs=freqs,
            mag_before=mag_before,
            results=results,
            sample_rate=audio.sample_rate,
            target_freq_hz=results[0]["metrics"]["measured_freq_hz"],
            max_freq_hz=clean_max_freq,
        )

        rows: list[list[Any]] = []
        wav_paths: list[str] = []
        player_updates: list[dict[str, Any]] = []
        clip_notes: list[str] = []
        for res in results:
            p = res["params"]
            m = res["metrics"]
            lvl = res["level_info"]
            wav_path = res.get("wav_path")
            rows.append(
                [
                    p["family"],
                    res["order"],
                    p["cutoff_label"],
                    f"{m['measured_freq_hz']:.2f}",
                    f"{m['m_before']:.6f}",
                    f"{m['m_after']:.6f}",
                    _format_reduction(m["reduction_pct"]),
                    _format_attenuation_db(m["attenuation_db"]),
                    _format_passband_pct(m["passband_preservation_pct"]),
                    _format_level_cell(lvl),
                ]
            )
            if wav_path:
                wav_paths.append(wav_path)
            player_updates.append(
                gr.update(value=wav_path, label=f"{p['family']} — Order {res['order']}")
            )
            note = _format_level_notice(f"Order {res['order']}", lvl)
            if note:
                clip_notes.append(note)

        while len(player_updates) < 3:
            idx = len(player_updates) + 1
            player_updates.append(gr.update(value=None, label=f"Order {idx} Audio"))

        order_list_str = ", ".join(str(o) for o in clean_orders)
        base_status = (
            f"**Success:** Completed filter-order experiment for {family} "
            f"{results[0]['params']['filter_type_key']} across orders [{order_list_str}]. "
            f"Exported {len(wav_paths)} filtered WAV files below."
        )
        level_summary: str | None = None
        if clip_notes:
            prefix = "**Peak Normalization Note:** " if norm_flag else "**Clipping Warning:** "
            level_summary = prefix + " ".join(clip_notes)
        range_note = _max_freq_notice(
            results[0]["metrics"]["requested_freq_hz"], clean_max_freq
        )
        status_md = _compose_status(base_status, [level_summary, range_note])

        return (
            status_md,
            fig,
            rows,
            player_updates[0],
            player_updates[1],
            player_updates[2],
            wav_paths,
        )

    except ValueError as exc:
        return f"**Validation Error:** {exc}", None, [], *empty_players, []
    except Exception as exc:
        return f"**Error:** {exc}", None, [], *empty_players, []


def build_app() -> gr.Blocks:
    """Construct and return the Gradio Blocks application."""
    with gr.Blocks(title="CSC567 Audio Noise Reduction") as demo:
        audio_state = gr.State(None)

        gr.Markdown(
            "# CSC567 Audio Noise Reduction Using Digital Filters\n"
            "Upload a WAV audio file (30–60 s recommended) or load the built-in 50 Hz hum demo, "
            "inspect its waveform and single-sided FFT spectrum to identify noise frequencies, and compare "
            "**Butterworth**, **Chebyshev I**, **Chebyshev II**, and **Elliptic** digital filters."
        )

        with gr.Row():
            with gr.Column(scale=1):
                # Do not hard-restrict file_types in HTML so invalid uploads can be tested cleanly.
                audio_file_input = gr.File(
                    label="Upload WAV Audio File (.wav)",
                    file_count="single",
                    type="filepath",
                )
                demo_btn = gr.Button(
                    "Load 30s Demo WAV (50 Hz Hum)",
                    variant="secondary",
                )
                upload_status = gr.Markdown("**Status:** Waiting for WAV file upload.")
                original_audio_player = gr.Audio(
                    label="Original Audio Playback (Mono Normalized)",
                    type="filepath",
                    interactive=False,
                )
            with gr.Column(scale=1):
                metadata_md = gr.Markdown(
                    "### Audio Metadata (Report Table 2.1)\n"
                    "Upload a `.wav` file or click **Load 30s Demo WAV (50 Hz Hum)** to inspect "
                    "filename, duration, sampling rate, channels, and sample count."
                )

        with gr.Row():
            gr.Markdown(
                "### Original Signal Overview (Noise Identification)\n"
                "Inspect the time-domain waveform and single-sided FFT spectrum below to locate dominant noise peaks before choosing filter cutoffs."
            )
            overview_max_freq = gr.Number(
                value=500.0,
                label="Overview FFT Max Frequency (Hz, 0 = Full Nyquist)",
                scale=1,
            )

        overview_plot = gr.Plot(
            label="Original Signal Overview (Waveform & FFT — Noise Identification)"
        )

        audio_file_input.change(
            fn=on_file_upload,
            inputs=[audio_file_input, overview_max_freq, audio_state],
            outputs=[
                metadata_md,
                upload_status,
                original_audio_player,
                overview_plot,
                audio_state,
            ],
        )
        demo_btn.click(
            fn=load_demo_wav,
            inputs=[overview_max_freq],
            outputs=[
                audio_file_input,
                metadata_md,
                upload_status,
                original_audio_player,
                overview_plot,
                audio_state,
            ],
        )
        overview_max_freq.change(
            fn=update_overview_plot,
            inputs=[overview_max_freq, audio_state],
            outputs=[overview_plot],
        )

        with gr.Tabs():
            with gr.Tab("1. Single Filter (Main GUI)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        single_ctrl = _create_filter_controls(
                            layout="sidebar",
                            include_family=True,
                            include_order=True,
                            dynamic_ripple=True,
                        )
                        apply_btn = gr.Button("Apply Filter", variant="primary")

                    with gr.Column(scale=2):
                        single_status = gr.Markdown(
                            "**Status:** Choose filter settings and click **Apply Filter**."
                        )
                        waveform_plot = gr.Plot(
                            label="Time-Domain Waveform (Before vs After)"
                        )
                        fft_plot = gr.Plot(
                            label="Single-Sided FFT Magnitude Spectrum (Before vs After)"
                        )
                        single_summary = gr.Markdown("")
                        with gr.Row():
                            filtered_audio_player = gr.Audio(
                                label="Filtered Audio Playback",
                                type="filepath",
                                interactive=False,
                            )
                            filtered_download = gr.File(
                                label="Download Filtered WAV",
                                file_count="single",
                                interactive=False,
                            )

                assert single_ctrl.family is not None
                assert single_ctrl.order is not None
                apply_btn.click(
                    fn=run_single_filter,
                    inputs=[
                        audio_file_input,
                        single_ctrl.family,
                        single_ctrl.filter_type,
                        single_ctrl.order,
                        single_ctrl.cutoff1,
                        single_ctrl.cutoff2,
                        single_ctrl.rp,
                        single_ctrl.rs,
                        single_ctrl.target_freq,
                        single_ctrl.max_freq,
                        single_ctrl.normalize,
                        audio_state,
                    ],
                    outputs=[
                        single_status,
                        waveform_plot,
                        fft_plot,
                        single_summary,
                        filtered_audio_player,
                        filtered_download,
                    ],
                )

            with gr.Tab("2. Compare All 4 Families"):
                gr.Markdown(
                    "Run **Butterworth**, **Chebyshev I**, **Chebyshev II**, and **Elliptic** "
                    "using identical settings to generate Report **Tables 3.3 & 4.2**, inspect both "
                    "waveforms and FFT spectra, audition all 4 results, and export all 4 filtered WAVs."
                )
                cmp_ctrl = _create_filter_controls(
                    layout="rows",
                    include_family=False,
                    include_order=True,
                    dynamic_ripple=False,
                )
                cmp_btn = gr.Button("Compare All 4 Filter Families", variant="primary")
                cmp_status = gr.Markdown("")
                cmp_wave_plot = gr.Plot(
                    label="Four-Family Time-Domain Waveform Comparison"
                )
                cmp_fft_plot = gr.Plot(
                    label="Four-Family FFT Magnitude Spectrum Comparison"
                )
                cmp_table = gr.Dataframe(
                    headers=COMPARE_TABLE_HEADERS,
                    datatype="str",
                    label="Filter Settings & Noise Magnitude Reduction (Report Tables 3.3 & 4.2)",
                    interactive=False,
                )
                with gr.Row():
                    cmp_audio_butter = gr.Audio(
                        label="Butterworth Filtered Audio",
                        type="filepath",
                        interactive=False,
                    )
                    cmp_audio_cheby1 = gr.Audio(
                        label="Chebyshev I Filtered Audio",
                        type="filepath",
                        interactive=False,
                    )
                with gr.Row():
                    cmp_audio_cheby2 = gr.Audio(
                        label="Chebyshev II Filtered Audio",
                        type="filepath",
                        interactive=False,
                    )
                    cmp_audio_ellip = gr.Audio(
                        label="Elliptic Filtered Audio",
                        type="filepath",
                        interactive=False,
                    )
                cmp_downloads = gr.File(
                    label="Download All 4 Filtered WAV Files",
                    file_count="multiple",
                    interactive=False,
                )

                assert cmp_ctrl.order is not None
                cmp_btn.click(
                    fn=run_compare_all,
                    inputs=[
                        audio_file_input,
                        cmp_ctrl.filter_type,
                        cmp_ctrl.order,
                        cmp_ctrl.cutoff1,
                        cmp_ctrl.cutoff2,
                        cmp_ctrl.rp,
                        cmp_ctrl.rs,
                        cmp_ctrl.target_freq,
                        cmp_ctrl.max_freq,
                        cmp_ctrl.normalize,
                        audio_state,
                    ],
                    outputs=[
                        cmp_status,
                        cmp_wave_plot,
                        cmp_fft_plot,
                        cmp_table,
                        cmp_audio_butter,
                        cmp_audio_cheby1,
                        cmp_audio_cheby2,
                        cmp_audio_ellip,
                        cmp_downloads,
                    ],
                )

            with gr.Tab("3. Filter-Order Experiment"):
                gr.Markdown(
                    "Compare one chosen filter family across **three distinct orders** "
                    "(e.g., 2, 4, and 6) while keeping all other parameters fixed (Report **Sections 3.5 & 4.4**)."
                )
                ord_ctrl = _create_filter_controls(
                    layout="rows",
                    include_family=True,
                    include_order=False,
                    include_three_orders=True,
                    dynamic_ripple=True,
                )
                ord_btn = gr.Button("Run Filter-Order Experiment", variant="primary")
                ord_status = gr.Markdown("")
                ord_plot = gr.Plot(
                    label="Effective Zero-Phase Response (dB) & Filtered FFT Across Orders"
                )
                ord_table = gr.Dataframe(
                    headers=ORDER_TABLE_HEADERS,
                    datatype="str",
                    label="Filter-Order Experiment Results",
                    interactive=False,
                )
                with gr.Row():
                    ord_audio_1 = gr.Audio(
                        label="Order 1 Audio",
                        type="filepath",
                        interactive=False,
                    )
                    ord_audio_2 = gr.Audio(
                        label="Order 2 Audio",
                        type="filepath",
                        interactive=False,
                    )
                    ord_audio_3 = gr.Audio(
                        label="Order 3 Audio",
                        type="filepath",
                        interactive=False,
                    )
                ord_downloads = gr.File(
                    label="Download Order-Experiment WAV Files",
                    file_count="multiple",
                    interactive=False,
                )

                assert ord_ctrl.family is not None
                assert ord_ctrl.orders is not None
                ord1, ord2, ord3 = ord_ctrl.orders
                ord_btn.click(
                    fn=run_order_exp,
                    inputs=[
                        audio_file_input,
                        ord_ctrl.family,
                        ord_ctrl.filter_type,
                        ord1,
                        ord2,
                        ord3,
                        ord_ctrl.cutoff1,
                        ord_ctrl.cutoff2,
                        ord_ctrl.rp,
                        ord_ctrl.rs,
                        ord_ctrl.target_freq,
                        ord_ctrl.max_freq,
                        ord_ctrl.normalize,
                        audio_state,
                    ],
                    outputs=[
                        ord_status,
                        ord_plot,
                        ord_table,
                        ord_audio_1,
                        ord_audio_2,
                        ord_audio_3,
                        ord_downloads,
                    ],
                )

    return demo


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the CSC567 Audio Noise Reduction Gradio application."
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Server host / IP to bind (default: Gradio default).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port to bind (default: Gradio default).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    parser.add_argument(
        "--inbrowser",
        action="store_true",
        help="Automatically open the app in the default web browser.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    app = build_app()
    launch_kwargs: dict[str, Any] = {
        "theme": gr.themes.Soft(),
        "allowed_paths": [str(OUTPUTS_DIR)],
    }
    if args.host is not None:
        launch_kwargs["server_name"] = args.host
    if args.port is not None:
        launch_kwargs["server_port"] = args.port
    if args.share:
        launch_kwargs["share"] = True
    if args.inbrowser:
        launch_kwargs["inbrowser"] = True
    app.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
