"""Gradio GUI application for CSC567 Audio Noise Reduction Using Digital Filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib.pyplot as plt

from dsp import (
    FILTER_FAMILIES,
    FILTER_TYPES,
    AudioData,
    apply_filter,
    compare_all_families,
    compute_single_sided_fft,
    format_audio_metadata,
    format_ripple_attenuation,
    load_wav,
    make_output_filename,
    measure_noise_reduction,
    run_order_experiment,
    save_wav,
)
from plotting import (
    plot_fft_comparison,
    plot_four_families_fft,
    plot_order_experiment,
    plot_waveforms,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _extract_filepath(file_obj: Any) -> str | None:
    """Handle either a string path or a Gradio file object."""
    if file_obj is None:
        return None
    if isinstance(file_obj, (str, Path)):
        return str(file_obj)
    return getattr(file_obj, "name", None)


def _load_or_error(file_obj: Any) -> AudioData:
    filepath = _extract_filepath(file_obj)
    if not filepath:
        raise ValueError("Please upload a .wav audio file first.")
    return load_wav(filepath)


def _format_reduction(pct: float | None) -> str:
    return f"{pct:.2f}%" if pct is not None else "N/A (M_before = 0)"


def on_file_upload(file_obj: Any) -> tuple[str, str, str | None]:
    """Validate uploaded WAV file, display metadata, and populate original audio player."""
    filepath = _extract_filepath(file_obj)
    if not filepath:
        return (
            "Upload a `.wav` audio file (30–60 seconds recommended) to inspect metadata and start filtering.",
            "**Status:** Waiting for WAV file upload.",
            None,
        )

    try:
        audio = load_wav(filepath)
    except ValueError as exc:
        return (
            "### Audio Metadata\nNo valid WAV loaded.",
            f"**Input Error:** {exc}",
            None,
        )
    except Exception as exc:
        return (
            "### Audio Metadata\nNo valid WAV loaded.",
            f"**Unexpected Error:** {exc}",
            None,
        )

    mono_path = OUTPUTS_DIR / f"_loaded_{Path(audio.filename).stem}.wav"
    saved_mono = save_wav(mono_path, audio.sample_rate, audio.samples)
    note = " (Stereo converted to mono)" if audio.converted_to_mono else ""
    return (
        format_audio_metadata(audio),
        f"**Status:** Loaded `{audio.filename}` ({audio.duration_sec:.2f} s @ {audio.sample_rate:,} Hz){note}.",
        saved_mono,
    )


def run_single_filter(
    file_obj: Any,
    family: str,
    filter_type_key: str,
    order: float,
    cutoff1_hz: float,
    cutoff2_hz: float,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    max_freq_hz: float,
) -> tuple[str, Any, Any, str, str | None, str | None]:
    """Apply a single chosen digital filter and return plots, metrics, and WAV output."""
    plt.close("all")
    try:
        audio = _load_or_error(file_obj)
        filtered, _, params = apply_filter(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            order=order,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=cutoff2_hz,
            rp_db=rp_db,
            rs_db=rs_db,
        )
        freqs, mag_before = compute_single_sided_fft(audio.samples, audio.sample_rate)
        _, mag_after = compute_single_sided_fft(filtered, audio.sample_rate)
        metrics = measure_noise_reduction(freqs, mag_before, mag_after, target_freq_hz)

        out_name = make_output_filename(
            audio.filename, params["family"], params["btype"], params["order"]
        )
        out_path = save_wav(OUTPUTS_DIR / out_name, audio.sample_rate, filtered)

        title_suffix = f"{params['family']}, {params['filter_type_key']}, Order {params['order']}"
        wave_fig = plot_waveforms(audio, filtered, title_suffix=title_suffix)
        fft_fig = plot_fft_comparison(
            freqs=freqs,
            mag_before=mag_before,
            mag_after=mag_after,
            target_freq_hz=metrics["measured_freq_hz"],
            max_freq_hz=max_freq_hz,
            title_suffix=title_suffix,
        )

        ripple_str = format_ripple_attenuation(
            params["family"], params["rp_db"], params["rs_db"]
        )
        red_str = _format_reduction(metrics["reduction_pct"])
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
                f"| **Magnitude Before ($M_{{\\text{{before}}}}$)** | {metrics['m_before']:.6f} |",
                f"| **Magnitude After ($M_{{\\text{{after}}}}$)** | {metrics['m_after']:.6f} |",
                f"| **Magnitude Reduction (%)** | **{red_str}** |",
            ]
        )

        status_md = (
            f"**Success:** Applied {params['family']} {params['filter_type_key']} "
            f"(Order {params['order']}, Cutoff {params['cutoff_label']}). "
            f"Saved `{out_name}`."
        )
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
    cutoff2_hz: float,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    max_freq_hz: float,
) -> tuple[str, Any, list[list[Any]], list[str]]:
    """Run all 4 filter families with identical parameters for Report Tables 3.3 & 4.2."""
    plt.close("all")
    try:
        audio = _load_or_error(file_obj)
        freqs, mag_before, results = compare_all_families(
            audio=audio,
            filter_type_key=filter_type_key,
            order=order,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=cutoff2_hz,
            rp_db=rp_db,
            rs_db=rs_db,
            target_freq_hz=target_freq_hz,
            output_dir=OUTPUTS_DIR,
        )

        fig = plot_four_families_fft(
            freqs=freqs,
            mag_before=mag_before,
            results=results,
            target_freq_hz=results[0]["metrics"]["measured_freq_hz"],
            max_freq_hz=max_freq_hz,
        )

        rows: list[list[Any]] = []
        wav_paths: list[str] = []
        for res in results:
            p = res["params"]
            m = res["metrics"]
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
                ]
            )
            wav_paths.append(res["wav_path"])

        status_md = (
            f"**Success:** Compared all 4 filter families using {results[0]['params']['filter_type_key']} "
            f"(Order {results[0]['params']['order']}, Cutoff {results[0]['params']['cutoff_label']}). "
            f"Exported 4 filtered WAV files below."
        )
        return status_md, fig, rows, wav_paths

    except ValueError as exc:
        return f"**Validation Error:** {exc}", None, [], []
    except Exception as exc:
        return f"**Error:** {exc}", None, [], []


def run_order_exp(
    file_obj: Any,
    family: str,
    filter_type_key: str,
    order1: float,
    order2: float,
    order3: float,
    cutoff1_hz: float,
    cutoff2_hz: float,
    rp_db: float,
    rs_db: float,
    target_freq_hz: float,
    max_freq_hz: float,
) -> tuple[str, Any, list[list[Any]]]:
    """Run the 3-order comparison experiment for Report Sections 3.5 and 4.4."""
    plt.close("all")
    try:
        audio = _load_or_error(file_obj)
        raw_orders = [order1, order2, order3]
        clean_orders: list[int] = []
        for val in raw_orders:
            if val is None or float(val) != int(val):
                raise ValueError(f"All filter orders must be integers (got {val}).")
            clean_orders.append(int(val))
        if len(set(clean_orders)) < 2:
            raise ValueError("Please choose distinct filter orders to compare (e.g., 2, 4, 6).")

        freqs, mag_before, results = run_order_experiment(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            orders=clean_orders,
            cutoff1_hz=cutoff1_hz,
            cutoff2_hz=cutoff2_hz,
            rp_db=rp_db,
            rs_db=rs_db,
            target_freq_hz=target_freq_hz,
        )

        fig = plot_order_experiment(
            freqs=freqs,
            mag_before=mag_before,
            results=results,
            sample_rate=audio.sample_rate,
            target_freq_hz=results[0]["metrics"]["measured_freq_hz"],
            max_freq_hz=max_freq_hz,
        )

        rows: list[list[Any]] = []
        for res in results:
            p = res["params"]
            m = res["metrics"]
            rows.append(
                [
                    p["family"],
                    res["order"],
                    p["cutoff_label"],
                    f"{m['measured_freq_hz']:.2f}",
                    f"{m['m_before']:.6f}",
                    f"{m['m_after']:.6f}",
                    _format_reduction(m["reduction_pct"]),
                ]
            )

        order_list_str = ", ".join(str(o) for o in clean_orders)
        status_md = (
            f"**Success:** Completed filter-order experiment for {family} "
            f"{results[0]['params']['filter_type_key']} across orders [{order_list_str}]."
        )
        return status_md, fig, rows

    except ValueError as exc:
        return f"**Validation Error:** {exc}", None, []
    except Exception as exc:
        return f"**Error:** {exc}", None, []


def build_app() -> gr.Blocks:
    """Construct and return the Gradio Blocks application."""
    filter_type_choices = list(FILTER_TYPES.keys())

    with gr.Blocks(title="CSC567 Audio Noise Reduction") as demo:
        gr.Markdown(
            "# CSC567 Audio Noise Reduction Using Digital Filters\n"
            "Upload a WAV audio file (30–60 s recommended), inspect its waveform and single-sided FFT spectrum, "
            "and compare **Butterworth**, **Chebyshev I**, **Chebyshev II**, and **Elliptic** digital filters."
        )

        with gr.Row():
            with gr.Column(scale=1):
                # Do not hard-restrict file_types in HTML so invalid uploads can be tested cleanly.
                audio_file_input = gr.File(
                    label="Upload WAV Audio File (.wav)",
                    file_count="single",
                    type="filepath",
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
                    "Upload a `.wav` file to inspect filename, duration, sampling rate, channels, and sample count."
                )

        audio_file_input.change(
            fn=on_file_upload,
            inputs=[audio_file_input],
            outputs=[metadata_md, upload_status, original_audio_player],
        )

        with gr.Tabs():
            with gr.Tab("1. Single Filter (Main GUI)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        family_in = gr.Dropdown(
                            choices=FILTER_FAMILIES,
                            value="Butterworth",
                            label="Filter Family",
                        )
                        type_in = gr.Dropdown(
                            choices=filter_type_choices,
                            value="Band-stop (BSF)",
                            label="Filter Type",
                        )
                        order_in = gr.Number(
                            value=4,
                            precision=0,
                            label="Filter Order (1–10)",
                        )
                        cutoff1_in = gr.Number(
                            value=45.0,
                            label="Low / Cutoff Frequency (Hz)",
                        )
                        cutoff2_in = gr.Number(
                            value=55.0,
                            label="High Cutoff Frequency (Hz) — used for Band-pass / Band-stop",
                        )
                        rp_in = gr.Number(
                            value=1.0,
                            label="Passband Ripple rp (dB) — Chebyshev I & Elliptic",
                        )
                        rs_in = gr.Number(
                            value=40.0,
                            label="Stopband Attenuation rs (dB) — Chebyshev II & Elliptic",
                        )
                        target_freq_in = gr.Number(
                            value=50.0,
                            label="Target Noise Frequency to Measure (Hz)",
                        )
                        max_freq_in = gr.Number(
                            value=500.0,
                            label="Spectrum Plot Max Frequency (Hz, 0 = Full Nyquist)",
                        )
                        apply_btn = gr.Button("Apply Filter", variant="primary")

                    with gr.Column(scale=2):
                        single_status = gr.Markdown(
                            "**Status:** Choose filter settings and click **Apply Filter**."
                        )
                        waveform_plot = gr.Plot(label="Time-Domain Waveform (Before vs After)")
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

                apply_btn.click(
                    fn=run_single_filter,
                    inputs=[
                        audio_file_input,
                        family_in,
                        type_in,
                        order_in,
                        cutoff1_in,
                        cutoff2_in,
                        rp_in,
                        rs_in,
                        target_freq_in,
                        max_freq_in,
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
                    "using identical settings to generate Report **Tables 3.3 & 4.2** and export all 4 filtered WAVs."
                )
                with gr.Row():
                    cmp_type = gr.Dropdown(
                        choices=filter_type_choices,
                        value="Band-stop (BSF)",
                        label="Filter Type",
                    )
                    cmp_order = gr.Number(value=4, precision=0, label="Filter Order (1–10)")
                    cmp_c1 = gr.Number(value=45.0, label="Low / Cutoff (Hz)")
                    cmp_c2 = gr.Number(value=55.0, label="High Cutoff (Hz)")
                with gr.Row():
                    cmp_rp = gr.Number(value=1.0, label="Passband Ripple rp (dB)")
                    cmp_rs = gr.Number(value=40.0, label="Stopband Attenuation rs (dB)")
                    cmp_target = gr.Number(value=50.0, label="Target Noise Frequency (Hz)")
                    cmp_max_freq = gr.Number(
                        value=500.0, label="Plot Max Frequency (Hz, 0 = Full Nyquist)"
                    )

                cmp_btn = gr.Button("Compare All 4 Filter Families", variant="primary")
                cmp_status = gr.Markdown("")
                cmp_plot = gr.Plot(label="Four-Family FFT Comparison")
                cmp_table = gr.Dataframe(
                    headers=[
                        "Filter Family",
                        "Filter Type",
                        "Cutoff(s) Hz",
                        "Order",
                        "Ripple / Attenuation",
                        "Measured Freq (Hz)",
                        "M_before",
                        "M_after",
                        "Reduction (%)",
                    ],
                    datatype="str",
                    label="Filter Settings & Noise Magnitude Reduction (Report Tables 3.3 & 4.2)",
                    interactive=False,
                )
                cmp_downloads = gr.File(
                    label="Download All 4 Filtered WAV Files",
                    file_count="multiple",
                    interactive=False,
                )

                cmp_btn.click(
                    fn=run_compare_all,
                    inputs=[
                        audio_file_input,
                        cmp_type,
                        cmp_order,
                        cmp_c1,
                        cmp_c2,
                        cmp_rp,
                        cmp_rs,
                        cmp_target,
                        cmp_max_freq,
                    ],
                    outputs=[cmp_status, cmp_plot, cmp_table, cmp_downloads],
                )

            with gr.Tab("3. Filter-Order Experiment"):
                gr.Markdown(
                    "Compare one chosen filter family across **three different orders** "
                    "(e.g., 2, 4, and 6) while keeping all other parameters fixed (Report **Sections 3.5 & 4.4**)."
                )
                with gr.Row():
                    ord_family = gr.Dropdown(
                        choices=FILTER_FAMILIES,
                        value="Butterworth",
                        label="Filter Family",
                    )
                    ord_type = gr.Dropdown(
                        choices=filter_type_choices,
                        value="Band-stop (BSF)",
                        label="Filter Type",
                    )
                    ord1 = gr.Number(value=2, precision=0, label="Order 1")
                    ord2 = gr.Number(value=4, precision=0, label="Order 2")
                    ord3 = gr.Number(value=6, precision=0, label="Order 3")
                with gr.Row():
                    ord_c1 = gr.Number(value=45.0, label="Low / Cutoff (Hz)")
                    ord_c2 = gr.Number(value=55.0, label="High Cutoff (Hz)")
                    ord_rp = gr.Number(value=1.0, label="Passband Ripple rp (dB)")
                    ord_rs = gr.Number(value=40.0, label="Stopband Attenuation rs (dB)")
                    ord_target = gr.Number(value=50.0, label="Target Noise Frequency (Hz)")
                    ord_max_freq = gr.Number(
                        value=500.0, label="Plot Max Frequency (Hz, 0 = Full Nyquist)"
                    )

                ord_btn = gr.Button("Run Filter-Order Experiment", variant="primary")
                ord_status = gr.Markdown("")
                ord_plot = gr.Plot(
                    label="Filter Magnitude Response (dB) & Filtered FFT Across Orders"
                )
                ord_table = gr.Dataframe(
                    headers=[
                        "Filter Family",
                        "Order",
                        "Cutoff(s) Hz",
                        "Measured Freq (Hz)",
                        "M_before",
                        "M_after",
                        "Reduction (%)",
                    ],
                    datatype="str",
                    label="Filter-Order Experiment Results",
                    interactive=False,
                )

                ord_btn.click(
                    fn=run_order_exp,
                    inputs=[
                        audio_file_input,
                        ord_family,
                        ord_type,
                        ord1,
                        ord2,
                        ord3,
                        ord_c1,
                        ord_c2,
                        ord_rp,
                        ord_rs,
                        ord_target,
                        ord_max_freq,
                    ],
                    outputs=[ord_status, ord_plot, ord_table],
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        theme=gr.themes.Soft(),
        allowed_paths=[str(OUTPUTS_DIR)],
    )
