"""Comprehensive tests for plotting.py helpers and regression checks."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

import dsp
import plotting


def _render_figure(fig: Figure) -> None:
    """Verify a Figure renders cleanly to PNG bytes via Agg without errors."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"


def _make_audio(
    samples: np.ndarray, sample_rate: int = 8000, filename: str = "test.wav"
) -> dsp.AudioData:
    return dsp.AudioData(
        filename=filename,
        sample_rate=sample_rate,
        original_channels=1,
        converted_to_mono=False,
        duration_sec=samples.size / float(sample_rate),
        num_samples=int(samples.size),
        samples=samples.astype(np.float64),
    )


def _make_normal_audio(sample_rate: int = 8000, duration_sec: float = 1.0) -> dsp.AudioData:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / sample_rate
    y = 0.4 * np.sin(2.0 * np.pi * 50.0 * t) + 0.3 * np.sin(2.0 * np.pi * 300.0 * t)
    return _make_audio(y, sample_rate=sample_rate, filename="normal.wav")


class TestDownsampleForPlot:
    def test_passthrough_when_n_le_max_points(self) -> None:
        samples = np.linspace(-1.0, 1.0, 500, dtype=np.float64)
        times, out = plotting._downsample_for_plot(samples, sample_rate=1000, max_points=500)
        assert times.size == 500
        assert out.size == 500
        assert np.array_equal(out, samples)

        times2, out2 = plotting._downsample_for_plot(samples, sample_rate=1000, max_points=1000)
        assert times2.size == 500
        assert np.array_equal(out2, samples)

    @pytest.mark.parametrize(
        ("n", "max_points"),
        [
            (101, 100),
            (150, 100),
            (199, 100),
            (1001, 1000),
            (1500, 1000),
            (1999, 1000),
            (102, 101),
            (180, 101),
        ],
    )
    def test_regression_max_points_lt_n_lt_2_max_points_never_exceeds_max_points(
        self, n: int, max_points: int
    ) -> None:
        samples = np.sin(np.linspace(0.0, 20.0 * np.pi, n))
        times, out = plotting._downsample_for_plot(samples, sample_rate=8000, max_points=max_points)
        assert times.shape == out.shape
        assert out.size <= max_points
        assert out.size >= 2

    def test_n_much_greater_than_max_points_preserves_peaks(self) -> None:
        n = 200_000
        samples = np.zeros(n, dtype=np.float64)
        samples[50_123] = 0.98
        samples[150_456] = -0.97
        times, out = plotting._downsample_for_plot(samples, sample_rate=16000, max_points=1000)
        assert times.shape == out.shape
        assert out.size <= 1000
        assert np.isclose(np.max(out), 0.98)
        assert np.isclose(np.min(out), -0.97)

    def test_tail_remainder_preservation(self) -> None:
        # Choose n and max_points so n % step != 0 and place a distinct spike in the tail.
        max_points = 100  # bins = 50
        n = 151  # ceil(151/50) = 4 -> num_full = 37, trimmed_len = 148, remainder = 3
        samples = np.zeros(n, dtype=np.float64)
        samples[-1] = 0.99
        samples[-2] = -0.88

        times, out = plotting._downsample_for_plot(samples, sample_rate=1000, max_points=max_points)
        assert out.size <= max_points
        assert np.isclose(np.max(out), 0.99)
        assert np.isclose(np.min(out), -0.88)
        assert times[-1] > 148 / 1000.0


class TestAllSixPlottingFunctions:
    @pytest.mark.parametrize("silent", [False, True])
    @pytest.mark.parametrize("max_freq_hz", [500.0, 0.0, None])
    @pytest.mark.parametrize("target_freq_hz", [50.0, 1200.0])
    def test_all_six_plots_valid_figures(
        self,
        tmp_path: Path,
        silent: bool,
        max_freq_hz: float | None,
        target_freq_hz: float,
    ) -> None:
        if silent:
            audio = _make_audio(np.zeros(8000, dtype=np.float64), sample_rate=8000, filename="silent.wav")
        else:
            audio = _make_normal_audio(sample_rate=8000, duration_sec=1.0)

        freqs, mag_before = dsp.compute_single_sided_fft(audio.samples, audio.sample_rate)
        filtered, _, _ = dsp.apply_filter(
            audio=audio,
            family="Butterworth",
            filter_type_key="Band-stop (BSF)",
            order=4,
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
        )
        _, mag_after = dsp.compute_single_sided_fft(filtered, audio.sample_rate)

        _, _, cmp_results = dsp.compare_all_families(
            audio=audio,
            filter_type_key="Band-stop (BSF)",
            order=4,
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
            rp_db=1.0,
            rs_db=40.0,
            target_freq_hz=target_freq_hz,
            output_dir=tmp_path,
            precomputed_fft=(freqs, mag_before),
        )
        _, _, ord_results = dsp.run_order_experiment(
            audio=audio,
            family="Butterworth",
            filter_type_key="Band-stop (BSF)",
            orders=[2, 4, 6],
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
            rp_db=1.0,
            rs_db=40.0,
            target_freq_hz=target_freq_hz,
            precomputed_fft=(freqs, mag_before),
        )

        figs = [
            plotting.plot_original_overview(audio, freqs, mag_before, max_freq_hz=max_freq_hz),
            plotting.plot_waveforms(audio, filtered, title_suffix="Butterworth"),
            plotting.plot_fft_comparison(
                freqs,
                mag_before,
                mag_after,
                target_freq_hz=target_freq_hz,
                max_freq_hz=max_freq_hz,
                title_suffix="Butterworth",
            ),
            plotting.plot_four_families_waveforms(audio, cmp_results),
            plotting.plot_four_families_fft(
                freqs,
                mag_before,
                cmp_results,
                target_freq_hz=target_freq_hz,
                max_freq_hz=max_freq_hz,
            ),
            plotting.plot_order_experiment(
                freqs,
                mag_before,
                ord_results,
                sample_rate=audio.sample_rate,
                target_freq_hz=target_freq_hz,
                max_freq_hz=max_freq_hz,
            ),
        ]
        for fig in figs:
            assert isinstance(fig, Figure)
            _render_figure(fig)

        # When target > max_freq_hz (with finite positive max_freq_hz), verify annotation is present.
        if max_freq_hz is not None and max_freq_hz > 0 and target_freq_hz > max_freq_hz:
            fft_texts = [t.get_text() for ax in figs[2].axes for t in ax.texts]
            assert any("Target" in txt and "plot max" in txt for txt in fft_texts)

            cmp_fig_texts = [t.get_text() for t in figs[4].texts]
            assert any("Target" in txt and "plot max" in txt for txt in cmp_fig_texts)

            ord_fig_texts = [t.get_text() for t in figs[5].texts]
            assert any("Target" in txt and "plot max" in txt for txt in ord_fig_texts)

    def test_empty_results_render_clean_placeholder(self) -> None:
        audio = _make_normal_audio()
        freqs, mag = dsp.compute_single_sided_fft(audio.samples, audio.sample_rate)
        for fig in (
            plotting.plot_four_families_waveforms(audio, []),
            plotting.plot_four_families_fft(freqs, mag, []),
            plotting.plot_order_experiment(freqs, mag, [], sample_rate=audio.sample_rate),
        ):
            assert isinstance(fig, Figure)
            _render_figure(fig)


class TestPlottingRegressions:
    def test_plot_four_families_fft_ylim_accommodates_filtered_peak_gt_original(self) -> None:
        freqs = np.linspace(0.0, 500.0, 501)
        mag_before = np.full_like(freqs, 0.2)
        boosted = np.full_like(freqs, 0.2)
        boosted[100] = 1.5  # Filtered peak 7.5x higher than original

        results = [
            {
                "family": fam,
                "mag_after": boosted if fam == "Chebyshev I" else mag_before * 0.5,
                "metrics": {"reduction_pct": 50.0},
            }
            for fam in dsp.FILTER_FAMILIES
        ]
        fig = plotting.plot_four_families_fft(
            freqs, mag_before, results, target_freq_hz=50.0, max_freq_hz=500.0
        )
        assert isinstance(fig, Figure)
        for ax in fig.axes:
            ymin, ymax = ax.get_ylim()
            assert ymin == 0.0
            assert ymax > 1.5

    def test_plot_order_experiment_zero_phase_40log10_and_deep_stopband_ylim(self) -> None:
        audio = _make_normal_audio(sample_rate=8000, duration_sec=1.0)
        freqs, mag_before = dsp.compute_single_sided_fft(audio.samples, audio.sample_rate)

        # 1. Verify Panel 1 uses effective zero-phase 40*log10|H| (~ -6.02 dB at Butterworth cutoff).
        cutoff_hz = 200.0
        _, _, butter_results = dsp.run_order_experiment(
            audio=audio,
            family="Butterworth",
            filter_type_key="Low-pass (LPF)",
            orders=[2, 4, 6],
            cutoff1_hz=cutoff_hz,
            cutoff2_hz=None,
            rp_db=1.0,
            rs_db=40.0,
            target_freq_hz=300.0,
            precomputed_fft=(freqs, mag_before),
        )
        fig_butter = plotting.plot_order_experiment(
            freqs,
            mag_before,
            butter_results,
            sample_rate=audio.sample_rate,
            target_freq_hz=300.0,
            max_freq_hz=500.0,
        )
        ax1 = fig_butter.axes[0]
        assert "sosfiltfilt" in ax1.get_title().lower() or "|h|²" in ax1.get_ylabel().lower()
        # Extract plotted curve for order 2 (first line) and check value at cutoff_hz = 200 Hz.
        line_ord2 = ax1.lines[0]
        xdata = np.asarray(line_ord2.get_xdata(), dtype=np.float64)
        ydata = np.asarray(line_ord2.get_ydata(), dtype=np.float64)
        val_at_cutoff = float(np.interp(cutoff_hz, xdata, ydata))
        # Zero-phase Butterworth at cutoff is -6.02 dB (single-pass would be -3.01 dB).
        assert np.isclose(val_at_cutoff, -6.0206, atol=0.15)
        assert val_at_cutoff < -5.5

        # 2. Verify deep stopband y-limits adapt for Chebyshev II / Elliptic with rs_db >= 60.
        for family in ("Chebyshev II", "Elliptic"):
            _, _, deep_results = dsp.run_order_experiment(
                audio=audio,
                family=family,
                filter_type_key="Low-pass (LPF)",
                orders=[2, 4],
                cutoff1_hz=200.0,
                cutoff2_hz=None,
                rp_db=1.0,
                rs_db=65.0,
                target_freq_hz=300.0,
                precomputed_fft=(freqs, mag_before),
            )
            fig_deep = plotting.plot_order_experiment(
                freqs,
                mag_before,
                deep_results,
                sample_rate=audio.sample_rate,
                target_freq_hz=300.0,
                max_freq_hz=500.0,
            )
            y_bottom, y_top = fig_deep.axes[0].get_ylim()
            assert y_bottom <= -130.0
            assert y_top >= 6.0
            _render_figure(fig_deep)
