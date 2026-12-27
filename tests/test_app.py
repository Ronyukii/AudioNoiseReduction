"""Comprehensive tests for app.py Gradio callbacks and generate_sample_wav.py."""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
from matplotlib.figure import Figure
from scipy.io import wavfile

import app
import dsp
import generate_sample_wav

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_test_wav(
    path: Path,
    sample_rate: int = 8000,
    duration_sec: float = 1.0,
    hum_freq: float = 50.0,
) -> Path:
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / sample_rate
    y = 0.4 * np.sin(2.0 * np.pi * hum_freq * t) + 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm16 = np.round(np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(path), sample_rate, pcm16)
    return path


def _write_square_wave_wav(path: Path, sample_rate: int = 8000, duration_sec: float = 1.0) -> Path:
    """Full-scale square wave whose Gibbs ringing after IIR filtering exceeds 1.0."""
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float64) / sample_rate
    sq = np.where(np.sin(2.0 * np.pi * 60.0 * t) >= 0.0, 0.99, -0.99)
    pcm16 = np.round(sq * 32767.0).astype(np.int16)
    wavfile.write(str(path), sample_rate, pcm16)
    return path


class TestAppConstructionAndImport:
    def test_build_app_constructs_cleanly(self) -> None:
        demo = app.build_app()
        assert isinstance(demo, gr.Blocks)

    def test_importing_app_creates_no_outputs_directory(self, tmp_path: Path) -> None:
        # Verify in a fresh interpreter that importing app does not create outputs/ if absent.
        outputs_existed_before = (REPO_ROOT / "outputs").exists()
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import app; print(app.OUTPUTS_DIR.name)",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "outputs"
        if not outputs_existed_before:
            assert not (REPO_ROOT / "outputs").exists()


class TestDemoAndUploadFlow:
    def test_load_demo_wav_writes_to_outputs_dir_and_populates_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)

        demo_str, metadata_md, status_md, saved_mono, overview_fig, state = app.load_demo_wav(
            overview_max_freq_hz=500.0
        )
        assert demo_str is not None
        assert Path(demo_str).parent == tmp_path
        assert Path(demo_str).is_file()
        assert "### Audio Metadata (Report Table 2.1)" in metadata_md
        assert "30.00 seconds" in metadata_md
        assert "16,000 Hz" in metadata_md
        assert "Loaded built-in 30s demo WAV" in status_md
        assert saved_mono is not None and Path(saved_mono).is_file()
        assert Path(saved_mono).parent == tmp_path
        assert isinstance(overview_fig, Figure)
        assert isinstance(state, dict)
        assert state["audio"].sample_rate == 16000
        assert np.isclose(state["audio"].duration_sec, 30.0)

    def test_on_file_upload_valid_and_cached_and_invalid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        wav_path = _write_test_wav(tmp_path / "input.wav")

        meta, status, player, fig, state = app.on_file_upload(str(wav_path), 500.0, None)
        assert "### Audio Metadata (Report Table 2.1)" in meta
        assert "`input.wav`" in meta
        assert "Loaded `input.wav`" in status
        assert player is not None and Path(player).is_file()
        assert isinstance(fig, Figure)
        assert isinstance(state, dict)
        assert state["filepath"] == str(wav_path)

        # Calling again with unchanged file reuses cached audio_state without re-reading disk.
        def _forbid_load(*args: object, **kwargs: object) -> None:
            raise AssertionError("load_wav should not be called on cache hit")

        monkeypatch.setattr(app, "load_wav", _forbid_load)
        meta2, status2, player2, fig2, state2 = app.on_file_upload(str(wav_path), 250.0, state)
        assert "`input.wav`" in meta2
        assert "Loaded `input.wav`" in status2
        assert player2 == player
        assert isinstance(fig2, Figure)
        assert state2 is state

    def test_on_file_upload_rejects_invalid_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)

        # None upload
        meta, status, player, fig, state = app.on_file_upload(None, 500.0, None)
        assert "Waiting for WAV file upload" in status
        assert player is None and fig is None and state is None

        # Non-WAV file
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("hello", encoding="utf-8")
        meta, status, player, fig, state = app.on_file_upload(str(txt_file), 500.0, None)
        assert "Input Error" in status
        assert player is None and fig is None and state is None

        # Corrupt WAV
        bad_wav = tmp_path / "bad.wav"
        bad_wav.write_bytes(b"corrupt")
        meta, status, player, fig, state = app.on_file_upload(str(bad_wav), 500.0, None)
        assert "Input Error" in status
        assert player is None and fig is None and state is None

    def test_update_overview_plot_and_visibility_helpers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        assert app.update_overview_plot(500.0, None) is None

        wav_path = _write_test_wav(tmp_path / "ov.wav")
        _, _, _, _, state = app.on_file_upload(str(wav_path), 500.0, None)
        fig = app.update_overview_plot(200.0, state)
        assert isinstance(fig, Figure)
        fig_full = app.update_overview_plot(0.0, state)
        assert isinstance(fig_full, Figure)

        # Dynamic visibility for cutoff2 across all 4 filter types
        for ft_key, btype in dsp.FILTER_TYPES.items():
            upd = app._cutoff2_update(ft_key)
            expected = btype in ("bandpass", "bandstop")
            assert upd["visible"] is expected
            assert upd["interactive"] is expected

        # Dynamic visibility for rp and rs across all 4 families
        expected_vis = {
            "Butterworth": (False, False),
            "Chebyshev I": (True, False),
            "Chebyshev II": (False, True),
            "Elliptic": (True, True),
        }
        for family, (exp_rp, exp_rs) in expected_vis.items():
            rp_upd, rs_upd = app._ripple_updates(family)
            assert rp_upd["visible"] is exp_rp and rp_upd["interactive"] is exp_rp
            assert rs_upd["visible"] is exp_rs and rs_upd["interactive"] is exp_rs


class TestRunSingleFilter:
    def test_single_filter_summary_no_latex_cache_reuse_and_unique_filenames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        wav_path = _write_test_wav(tmp_path / "tone.wav")
        _, _, _, _, state = app.on_file_upload(str(wav_path), 500.0, None)

        # Enforce cache reuse by forbidding disk reload.
        def _forbid_load(*args: object, **kwargs: object) -> None:
            raise AssertionError("load_wav should not be called when valid audio_state is provided")

        monkeypatch.setattr(app, "load_wav", _forbid_load)

        status1, wave1, fft1, summary1, player1, dl1 = app.run_single_filter(
            str(wav_path),
            "Butterworth",
            "Band-stop (BSF)",
            4,
            45.0,
            55.0,
            1.0,
            40.0,
            50.0,
            500.0,
            False,
            state,
        )
        assert "**Success:**" in status1
        assert isinstance(wave1, Figure)
        assert isinstance(fft1, Figure)
        assert player1 is not None and player1 == dl1
        assert Path(player1).is_file()
        assert Path(player1).parent == tmp_path

        # CSC567 summary rows and zero raw '$' LaTeX artifacts
        assert "$" not in summary1
        assert "$" not in status1
        for expected_field in (
            "Filter Family",
            "Filter Type",
            "Cutoff(s)",
            "Order",
            "Ripple / Attenuation",
            "Magnitude Before (M<sub>before</sub>)",
            "Magnitude After (M<sub>after</sub>)",
            "Magnitude Reduction (%)",
            "Attenuation (dB)",
            "Band-RMS Reduction",
            "Passband Preservation (%)",
            "Output Peak / Clipping",
        ):
            assert expected_field in summary1

        # Repeated run produces a unique output filename
        status2, _, _, _, player2, dl2 = app.run_single_filter(
            str(wav_path),
            "Butterworth",
            "Band-stop (BSF)",
            4,
            45.0,
            55.0,
            1.0,
            40.0,
            50.0,
            500.0,
            False,
            state,
        )
        assert "**Success:**" in status2
        assert player2 is not None and player2 == dl2
        assert Path(player2).is_file()
        assert Path(player2).name != Path(player1).name

    def test_single_filter_clipping_warning_vs_peak_normalization_and_max_freq_notice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        sq_path = _write_square_wave_wav(tmp_path / "square.wav")

        # Low-pass filtering a full-scale 60 Hz square wave at 300 Hz causes Gibbs overshoot > 1.0.
        status_clip, _, _, summary_clip, out_clip, _ = app.run_single_filter(
            str(sq_path),
            "Butterworth",
            "Low-pass (LPF)",
            4,
            300.0,
            None,
            1.0,
            40.0,
            600.0,  # > max_freq_hz=200.0 to trigger Plot Range Notice
            200.0,
            False,
            None,
        )
        assert "**Clipping Warning:**" in status_clip
        assert "**Plot Range Notice:**" in status_clip
        assert "Clipped" in summary_clip
        assert out_clip is not None and Path(out_clip).is_file()

        status_norm, _, _, summary_norm, out_norm, _ = app.run_single_filter(
            str(sq_path),
            "Butterworth",
            "Low-pass (LPF)",
            4,
            300.0,
            None,
            1.0,
            40.0,
            600.0,
            200.0,
            True,
            None,
        )
        assert "**Peak Normalization Note:**" in status_norm
        assert "**Clipping Warning:**" not in status_norm
        assert "**Plot Range Notice:**" in status_norm
        assert "Normalized" in summary_norm
        assert out_norm is not None and Path(out_norm).is_file()

        # Verify saved normalized WAV does not clip at full scale across interior peaks
        reloaded = dsp.load_wav(out_norm)
        assert float(np.max(np.abs(reloaded.samples))) <= 1.0


class TestRunCompareAll:
    def test_compare_all_columns_figures_players_and_downloads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        wav_path = _write_test_wav(tmp_path / "cmp.wav")
        _, _, _, _, state = app.on_file_upload(str(wav_path), 500.0, None)

        # Verify 9 original columns preserved in exact order + appended columns
        assert app.COMPARE_TABLE_HEADERS[:9] == [
            "Filter Family",
            "Filter Type",
            "Cutoff(s) Hz",
            "Order",
            "Ripple / Attenuation",
            "Measured Freq (Hz)",
            "M_before",
            "M_after",
            "Reduction (%)",
        ]
        assert app.COMPARE_TABLE_HEADERS[9:] == [
            "Attenuation (dB)",
            "Passband Preserved (%)",
            "Peak / Clipping",
        ]

        (
            status,
            wave_fig,
            fft_fig,
            rows,
            p_butter,
            p_cheby1,
            p_cheby2,
            p_ellip,
            downloads,
        ) = app.run_compare_all(
            str(wav_path),
            "Band-stop (BSF)",
            4,
            45.0,
            55.0,
            1.0,
            40.0,
            50.0,
            500.0,
            False,
            state,
        )
        assert "**Success:**" in status
        assert isinstance(wave_fig, Figure)
        assert isinstance(fft_fig, Figure)
        assert len(rows) == 4
        assert [row[0] for row in rows] == dsp.FILTER_FAMILIES
        assert all(len(row) == len(app.COMPARE_TABLE_HEADERS) for row in rows)

        players = [p_butter, p_cheby1, p_cheby2, p_ellip]
        assert len(downloads) == 4
        assert players == downloads
        for p in players:
            assert p is not None
            path_obj = Path(p)
            assert path_obj.is_file()
            assert path_obj.parent == tmp_path


class TestRunOrderExp:
    def test_order_exp_columns_ascending_sort_and_audio_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        wav_path = _write_test_wav(tmp_path / "ord.wav")
        _, _, _, _, state = app.on_file_upload(str(wav_path), 500.0, None)

        # Verify 7 original columns preserved in exact order + appended columns
        assert app.ORDER_TABLE_HEADERS[:7] == [
            "Filter Family",
            "Order",
            "Cutoff(s) Hz",
            "Measured Freq (Hz)",
            "M_before",
            "M_after",
            "Reduction (%)",
        ]
        assert app.ORDER_TABLE_HEADERS[7:] == [
            "Attenuation (dB)",
            "Passband Preserved (%)",
            "Peak / Clipping",
        ]

        # Pass unsorted [6, 2, 4] and verify ascending sort -> [2, 4, 6]
        status, fig, rows, u1, u2, u3, downloads = app.run_order_exp(
            str(wav_path),
            "Butterworth",
            "Band-stop (BSF)",
            6,
            2,
            4,
            45.0,
            55.0,
            1.0,
            40.0,
            50.0,
            500.0,
            False,
            state,
        )
        assert "**Success:**" in status
        assert "[2, 4, 6]" in status
        assert isinstance(fig, Figure)
        assert len(rows) == 3
        assert [row[1] for row in rows] == [2, 4, 6]
        assert all(len(row) == len(app.ORDER_TABLE_HEADERS) for row in rows)

        assert len(downloads) == 3
        for upd, expected_order, dl_path in zip((u1, u2, u3), (2, 4, 6), downloads):
            assert upd["value"] == dl_path
            assert f"Order {expected_order}" in upd["label"]
            path_obj = Path(dl_path)
            assert path_obj.is_file()
            assert path_obj.parent == tmp_path

    @pytest.mark.parametrize(
        ("orders", "expected_substr"),
        [
            ((2, 2, 4), "distinct"),
            ((True, 4, 6), "finite integers"),
            ((2, False, 6), "finite integers"),
            ((np.nan, 4, 6), "finite integers"),
            ((2, np.inf, 6), "finite integers"),
            ((2, -np.inf, 6), "finite integers"),
            ((2.5, 4, 6), "finite integers"),
            ((0, 4, 6), "between"),
            ((2, 4, 11), "between"),
        ],
    )
    def test_order_exp_rejects_duplicates_bool_nan_inf_and_invalid(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        orders: tuple[object, object, object],
        expected_substr: str,
    ) -> None:
        monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
        wav_path = _write_test_wav(tmp_path / "ord_bad.wav")
        _, _, _, _, state = app.on_file_upload(str(wav_path), 500.0, None)

        status, fig, rows, u1, u2, u3, downloads = app.run_order_exp(
            str(wav_path),
            "Butterworth",
            "Band-stop (BSF)",
            orders[0],  # type: ignore[arg-type]
            orders[1],  # type: ignore[arg-type]
            orders[2],  # type: ignore[arg-type]
            45.0,
            55.0,
            1.0,
            40.0,
            50.0,
            500.0,
            False,
            state,
        )
        assert "**Validation Error:**" in status
        assert expected_substr in status
        assert fig is None
        assert rows == []
        assert downloads == []
        assert u1["value"] is None and u2["value"] is None and u3["value"] is None


class TestGenerateSampleWav:
    def test_default_duration_is_30s(self) -> None:
        sig = inspect.signature(generate_sample_wav.generate_demo_wav)
        assert sig.parameters["duration_sec"].default == 30.0

        parser = generate_sample_wav._build_parser()
        defaults = parser.parse_args([])
        assert defaults.duration == 30.0
        assert defaults.sample_rate == 16000
        assert defaults.noise_freq == 50.0

    def test_cli_smoke_test_and_50hz_spectral_peak(self, tmp_path: Path) -> None:
        out_wav = tmp_path / "cli_demo.wav"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "generate_sample_wav.py"),
                "--output",
                str(out_wav),
                "--duration",
                "2.0",
                "--sample-rate",
                "16000",
                "--noise-freq",
                "50.0",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Generated:" in proc.stdout
        assert out_wav.is_file()

        audio = dsp.load_wav(out_wav)
        assert audio.sample_rate == 16000
        assert np.isclose(audio.duration_sec, 2.0)

        freqs, mag = dsp.compute_single_sided_fft(audio.samples, audio.sample_rate)
        # Exclude DC bin; 50 Hz mains hum should be the dominant spectral peak.
        peak_idx = 1 + int(np.argmax(mag[1:]))
        peak_freq = float(freqs[peak_idx])
        assert np.isclose(peak_freq, 50.0, atol=1.0)
        assert float(mag[peak_idx]) > 0.15

    def test_invalid_arguments_raise_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="duration_sec"):
            generate_sample_wav.generate_demo_wav(tmp_path / "x.wav", duration_sec=0.0)
        with pytest.raises(ValueError, match="sample_rate"):
            generate_sample_wav.generate_demo_wav(tmp_path / "x.wav", sample_rate=0)
        with pytest.raises(ValueError, match="noise_amp"):
            generate_sample_wav.generate_demo_wav(tmp_path / "x.wav", noise_amp=-0.1)
        with pytest.raises(ValueError, match="noise_freq_hz"):
            generate_sample_wav.generate_demo_wav(tmp_path / "x.wav", noise_freq_hz=-5.0)


class TestAppCliAndLaunchers:
    def test_parse_args_supports_inbrowser_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["app.py"])
        args_default = app._parse_args()
        assert args_default.inbrowser is False

        monkeypatch.setattr(sys, "argv", ["app.py", "--inbrowser", "--port", "7861"])
        args_enabled = app._parse_args()
        assert args_enabled.inbrowser is True
        assert args_enabled.port == 7861

    def test_one_click_launcher_files_exist(self) -> None:
        for name in ("run_app.bat", "generate_demo.bat", "run_tests.bat", "run_app.sh"):
            assert (REPO_ROOT / name).is_file(), f"Missing launcher: {name}"
