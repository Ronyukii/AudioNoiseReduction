"""Comprehensive tests for dsp.py core DSP functions and invariants."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

import dsp


def _write_wav(path: Path, sample_rate: int, data: np.ndarray) -> Path:
    wavfile.write(str(path), sample_rate, data)
    return path


def _make_hum_plus_tone_audio(
    sample_rate: int = 8000,
    duration_sec: float = 2.0,
    hum_freq: float = 50.0,
    hum_amp: float = 0.4,
    tone_freq: float = 440.0,
    tone_amp: float = 0.4,
    filename: str = "synthetic_50hz.wav",
) -> dsp.AudioData:
    n = int(round(sample_rate * duration_sec))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    samples = hum_amp * np.sin(2.0 * np.pi * hum_freq * t) + tone_amp * np.sin(
        2.0 * np.pi * tone_freq * t
    )
    return dsp.AudioData(
        filename=filename,
        sample_rate=sample_rate,
        original_channels=1,
        converted_to_mono=False,
        duration_sec=n / float(sample_rate),
        num_samples=n,
        samples=samples,
    )


class TestLoadWav:
    def test_load_wav_uint8_mono(self, tmp_path: Path) -> None:
        sr = 8000
        raw = np.array([0, 64, 128, 192, 255] * 20, dtype=np.uint8)
        wav_path = _write_wav(tmp_path / "u8.wav", sr, raw)

        audio = dsp.load_wav(wav_path)
        assert audio.filename == "u8.wav"
        assert audio.sample_rate == sr
        assert audio.original_channels == 1
        assert audio.converted_to_mono is False
        assert audio.num_samples == raw.size
        assert np.isclose(audio.duration_sec, raw.size / float(sr))
        assert audio.samples.dtype == np.float64
        assert np.isclose(audio.samples[0], -1.0)
        assert np.isclose(audio.samples[2], 0.0)
        assert np.isclose(audio.samples[4], 127.0 / 128.0)

    def test_load_wav_int16_mono(self, tmp_path: Path) -> None:
        sr = 8000
        raw = np.linspace(-32768, 32767, 128, dtype=np.int16)
        wav_path = _write_wav(tmp_path / "i16.wav", sr, raw)

        audio = dsp.load_wav(wav_path)
        assert audio.original_channels == 1
        assert audio.converted_to_mono is False
        assert np.isclose(audio.samples[0], -1.0)
        assert np.isclose(audio.samples[-1], 32767.0 / 32768.0)
        assert float(np.max(np.abs(audio.samples))) <= 1.0

    def test_load_wav_int32_mono(self, tmp_path: Path) -> None:
        sr = 8000
        raw = np.linspace(-2147483648, 2147483647, 128, dtype=np.int32)
        wav_path = _write_wav(tmp_path / "i32.wav", sr, raw)

        audio = dsp.load_wav(wav_path)
        assert audio.original_channels == 1
        assert np.isclose(audio.samples[0], -1.0)
        assert np.isclose(audio.samples[-1], 2147483647.0 / 2147483648.0)

    def test_load_wav_float32_peak_le_one(self, tmp_path: Path) -> None:
        sr = 8000
        t = np.arange(128, dtype=np.float32) / sr
        raw = (0.5 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
        wav_path = _write_wav(tmp_path / "f32_le1.wav", sr, raw)

        audio = dsp.load_wav(wav_path)
        assert np.allclose(audio.samples, raw.astype(np.float64), atol=1e-6)
        assert np.isclose(np.max(np.abs(audio.samples)), np.max(np.abs(raw)), atol=1e-6)

    def test_load_wav_float32_peak_gt_one_scales_down(self, tmp_path: Path) -> None:
        sr = 8000
        raw = np.linspace(-2.5, 5.0, 128, dtype=np.float32)
        wav_path = _write_wav(tmp_path / "f32_gt1.wav", sr, raw)

        audio = dsp.load_wav(wav_path)
        assert np.isclose(np.max(np.abs(audio.samples)), 1.0)
        assert np.allclose(audio.samples, raw.astype(np.float64) / 5.0, atol=1e-6)

    def test_load_wav_stereo_2ch_converts_to_mono(self, tmp_path: Path) -> None:
        sr = 8000
        left = np.full(128, 16384, dtype=np.int16)
        right = np.full(128, -16384, dtype=np.int16)
        stereo = np.column_stack([left, right])
        wav_path = _write_wav(tmp_path / "stereo.wav", sr, stereo)

        audio = dsp.load_wav(wav_path)
        assert audio.original_channels == 2
        assert audio.converted_to_mono is True
        assert audio.samples.ndim == 1
        assert audio.num_samples == 128
        assert np.allclose(audio.samples, 0.0, atol=1e-9)

    def test_load_wav_multichannel_4ch_converts_to_mono(self, tmp_path: Path) -> None:
        sr = 8000
        ch = np.column_stack(
            [
                np.full(128, 0.2, dtype=np.float32),
                np.full(128, 0.4, dtype=np.float32),
                np.full(128, 0.6, dtype=np.float32),
                np.full(128, 0.8, dtype=np.float32),
            ]
        )
        wav_path = _write_wav(tmp_path / "quad.wav", sr, ch)

        audio = dsp.load_wav(wav_path)
        assert audio.original_channels == 4
        assert audio.converted_to_mono is True
        assert audio.samples.ndim == 1
        assert np.allclose(audio.samples, 0.5, atol=1e-6)

    def test_load_wav_2d_single_channel(self, tmp_path: Path) -> None:
        sr = 8000
        col = np.linspace(-0.5, 0.5, 128, dtype=np.float32).reshape(-1, 1)
        wav_path = _write_wav(tmp_path / "mono2d.wav", sr, col)

        audio = dsp.load_wav(wav_path)
        assert audio.original_channels == 1
        assert audio.converted_to_mono is False
        assert audio.samples.ndim == 1
        assert audio.num_samples == 128
        assert np.allclose(audio.samples, col[:, 0], atol=1e-6)

    def test_load_wav_rejects_none_and_empty_path(self) -> None:
        with pytest.raises(ValueError, match="No file provided"):
            dsp.load_wav(None)
        with pytest.raises(ValueError, match="No file provided"):
            dsp.load_wav("")

    def test_load_wav_rejects_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not found"):
            dsp.load_wav(tmp_path / "does_not_exist.wav")

    def test_load_wav_rejects_non_wav_suffix(self, tmp_path: Path) -> None:
        mp3_path = tmp_path / "clip.mp3"
        mp3_path.write_bytes(b"not a wav")
        with pytest.raises(ValueError, match="Invalid file type"):
            dsp.load_wav(mp3_path)

    def test_load_wav_rejects_corrupt_file(self, tmp_path: Path) -> None:
        corrupt = tmp_path / "corrupt.wav"
        corrupt.write_bytes(b"RIFF_GARBAGE_DATA_NOT_A_REAL_WAV")
        with pytest.raises(ValueError, match="Unable to read"):
            dsp.load_wav(corrupt)

    def test_load_wav_rejects_empty_wav(self, tmp_path: Path) -> None:
        empty_wav = _write_wav(tmp_path / "empty.wav", 8000, np.array([], dtype=np.int16))
        with pytest.raises(ValueError, match="empty"):
            dsp.load_wav(empty_wav)

    def test_load_wav_rejects_below_min_samples(self, tmp_path: Path) -> None:
        short_wav = _write_wav(
            tmp_path / "short.wav",
            8000,
            np.zeros(dsp.MIN_SAMPLES - 1, dtype=np.int16),
        )
        with pytest.raises(ValueError, match="too short"):
            dsp.load_wav(short_wav)

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_load_wav_rejects_float_nan_and_inf_before_scaling(
        self, tmp_path: Path, bad_val: float
    ) -> None:
        data = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
        data[10] = np.float32(bad_val)
        bad_wav = _write_wav(tmp_path / "nonfinite.wav", 8000, data)
        with pytest.raises(ValueError, match="NaN or infinite"):
            dsp.load_wav(bad_wav)


class TestFormatAudioMetadata:
    @pytest.mark.parametrize(
        ("channels", "converted", "expected_label"),
        [
            (1, False, "Mono (1 channel)"),
            (2, True, "Stereo (2 ch, converted to mono)"),
            (4, True, "Multi-channel (4 ch, converted to mono)"),
        ],
    )
    def test_metadata_table_structure_and_channel_labels(
        self, channels: int, converted: bool, expected_label: str
    ) -> None:
        audio = dsp.AudioData(
            filename="sample.wav",
            sample_rate=16000,
            original_channels=channels,
            converted_to_mono=converted,
            duration_sec=30.0,
            num_samples=480000,
            samples=np.zeros(480000, dtype=np.float64),
        )
        md = dsp.format_audio_metadata(audio)
        assert "### Audio Metadata (Report Table 2.1)" in md
        assert "| Audio Attribute | Value |" in md
        assert "`sample.wav`" in md
        assert "30.00 seconds" in md
        assert "16,000 Hz" in md
        assert "8,000.0 Hz" in md
        assert expected_label in md
        assert "480,000" in md


class TestOutputLevelAndSaveWav:
    def test_analyze_output_level_non_clipping(self) -> None:
        samples = np.array([-0.5, 0.0, 0.75, -0.25], dtype=np.float64)
        info = dsp.analyze_output_level(samples, normalize=False)
        assert np.isclose(info["peak"], 0.75)
        assert info["would_clip"] is False
        assert info["clipped_samples"] == 0
        assert info["clipped_pct"] == 0.0
        assert info["normalized"] is False
        assert info["gain_factor"] == 1.0

        info_norm = dsp.analyze_output_level(samples, normalize=True)
        assert info_norm["normalized"] is False
        assert info_norm["gain_factor"] == 1.0

    def test_analyze_output_level_clipping_and_normalization(self) -> None:
        samples = np.array([-2.0, -0.5, 0.5, 1.5], dtype=np.float64)

        info_raw = dsp.analyze_output_level(samples, normalize=False)
        assert np.isclose(info_raw["peak"], 2.0)
        assert info_raw["would_clip"] is True
        assert info_raw["clipped_samples"] == 2
        assert np.isclose(info_raw["clipped_pct"], 50.0)
        assert info_raw["normalized"] is False
        assert info_raw["gain_factor"] == 1.0

        info_norm = dsp.analyze_output_level(samples, normalize=True)
        assert np.isclose(info_norm["peak"], 2.0)
        assert info_norm["would_clip"] is True
        assert info_norm["normalized"] is True
        assert np.isclose(info_norm["gain_factor"], 0.5)

    def test_analyze_output_level_empty_and_nonfinite(self) -> None:
        empty_info = dsp.analyze_output_level(np.array([], dtype=np.float64))
        assert empty_info["peak"] == 0.0
        assert empty_info["would_clip"] is False
        assert empty_info["gain_factor"] == 1.0

        with pytest.raises(ValueError, match="NaN or infinite"):
            dsp.analyze_output_level(np.array([0.1, np.nan]))

    def test_save_wav_normalize_false_vs_true(self, tmp_path: Path) -> None:
        sr = 8000
        samples = np.linspace(-2.0, 2.0, 200, dtype=np.float64)

        raw_path = Path(dsp.save_wav(tmp_path / "raw.wav", sr, samples, normalize=False))
        norm_path = Path(dsp.save_wav(tmp_path / "norm.wav", sr, samples, normalize=True))

        sr_r, pcm_r = wavfile.read(str(raw_path))
        sr_n, pcm_n = wavfile.read(str(norm_path))
        assert sr_r == sr and sr_n == sr
        assert pcm_r.dtype == np.int16 and pcm_n.dtype == np.int16

        # Without normalization, values |x| > 1.0 saturate at +/-32767.
        assert int(np.count_nonzero(np.abs(pcm_r) == 32767)) > 50

        # With normalization, samples are scaled by 1/2.0 so only exact endpoints hit +/-32767
        # and the interior remains strictly linear with zero clipping distortion.
        expected_norm = np.round((samples / 2.0) * 32767.0).astype(np.int16)
        assert np.array_equal(pcm_n, expected_norm)
        assert float(np.max(np.abs(pcm_n))) <= 32767.0

        # Also verify round-trip loaded peak <= 1.0.
        reloaded = dsp.load_wav(norm_path)
        assert float(np.max(np.abs(reloaded.samples))) <= 1.0


class TestValidateAndApplyFilter:
    @pytest.mark.parametrize("family", dsp.FILTER_FAMILIES)
    @pytest.mark.parametrize("filter_type_key", list(dsp.FILTER_TYPES.keys()))
    def test_all_four_families_x_four_filter_types(
        self, family: str, filter_type_key: str
    ) -> None:
        audio = _make_hum_plus_tone_audio(sample_rate=8000, duration_sec=0.5)
        btype = dsp.FILTER_TYPES[filter_type_key]
        c1 = 100.0
        c2 = 300.0 if btype in ("bandpass", "bandstop") else None

        filtered, sos, params = dsp.apply_filter(
            audio=audio,
            family=family,
            filter_type_key=filter_type_key,
            order=4,
            cutoff1_hz=c1,
            cutoff2_hz=c2,
            rp_db=1.0,
            rs_db=40.0,
        )
        assert filtered.shape == audio.samples.shape
        assert np.all(np.isfinite(filtered))
        assert sos.ndim == 2 and sos.shape[1] == 6
        assert params["family"] == family
        assert params["btype"] == btype
        assert params["order"] == 4

    def test_validate_rejects_invalid_family_and_type(self) -> None:
        with pytest.raises(ValueError, match="Unsupported filter family"):
            dsp.validate_filter_params("Bessel", "Low-pass (LPF)", 4, 8000, 100.0, None, 1.0, 40.0)
        with pytest.raises(ValueError, match="Unsupported filter type"):
            dsp.validate_filter_params("Butterworth", "Notch", 4, 8000, 100.0, None, 1.0, 40.0)

    @pytest.mark.parametrize("bad_order", [0, -2, 11, 2.5, None, True, False, np.nan, np.inf, "abc"])
    def test_validate_rejects_invalid_order(self, bad_order: object) -> None:
        with pytest.raises(ValueError, match="order"):
            dsp.validate_filter_params(
                "Butterworth", "Low-pass (LPF)", bad_order, 8000, 100.0, None, 1.0, 40.0  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("bad_sr", [0, -8000, 8000.5, True, False, np.nan, np.inf])
    def test_validate_rejects_invalid_sample_rate(self, bad_sr: object) -> None:
        with pytest.raises(ValueError, match="Sampling rate"):
            dsp.validate_filter_params(
                "Butterworth", "Low-pass (LPF)", 4, bad_sr, 100.0, None, 1.0, 40.0  # type: ignore[arg-type]
            )

    def test_validate_rejects_invalid_cutoffs(self) -> None:
        # LPF out of range
        with pytest.raises(ValueError, match="cutoff"):
            dsp.validate_filter_params("Butterworth", "Low-pass (LPF)", 4, 8000, 0.0, None, 1.0, 40.0)
        with pytest.raises(ValueError, match="cutoff"):
            dsp.validate_filter_params("Butterworth", "Low-pass (LPF)", 4, 8000, 4000.0, None, 1.0, 40.0)

        # BSF missing cutoff2, c1 >= c2, out of Nyquist
        with pytest.raises(ValueError, match="High cutoff"):
            dsp.validate_filter_params("Butterworth", "Band-stop (BSF)", 4, 8000, 45.0, None, 1.0, 40.0)
        with pytest.raises(ValueError, match="strictly less"):
            dsp.validate_filter_params("Butterworth", "Band-stop (BSF)", 4, 8000, 60.0, 50.0, 1.0, 40.0)
        with pytest.raises(ValueError, match="strictly less"):
            dsp.validate_filter_params("Butterworth", "Band-pass (BPF)", 4, 8000, 50.0, 50.0, 1.0, 40.0)
        with pytest.raises(ValueError, match="Nyquist"):
            dsp.validate_filter_params("Butterworth", "Band-stop (BSF)", 4, 8000, 45.0, 4500.0, 1.0, 40.0)

    @pytest.mark.parametrize("bad_val", [True, False, np.nan, np.inf, -np.inf])
    def test_validate_rejects_bool_nan_inf_for_cutoffs_rp_rs(self, bad_val: object) -> None:
        with pytest.raises(ValueError):
            dsp.validate_filter_params(
                "Elliptic", "Band-stop (BSF)", 4, 8000, bad_val, 55.0, 1.0, 40.0  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            dsp.validate_filter_params(
                "Elliptic", "Band-stop (BSF)", 4, 8000, 45.0, bad_val, 1.0, 40.0  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            dsp.validate_filter_params(
                "Elliptic", "Band-stop (BSF)", 4, 8000, 45.0, 55.0, bad_val, 40.0  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            dsp.validate_filter_params(
                "Elliptic", "Band-stop (BSF)", 4, 8000, 45.0, 55.0, 1.0, bad_val  # type: ignore[arg-type]
            )

    def test_validate_rejects_invalid_rp_rs_and_elliptic_rs_le_rp(self) -> None:
        with pytest.raises(ValueError, match="Passband ripple"):
            dsp.validate_filter_params("Chebyshev I", "Low-pass (LPF)", 4, 8000, 100.0, None, 0.0, 40.0)
        with pytest.raises(ValueError, match="Stopband attenuation"):
            dsp.validate_filter_params("Chebyshev II", "Low-pass (LPF)", 4, 8000, 100.0, None, 1.0, 0.0)
        with pytest.raises(ValueError, match="greater than passband ripple"):
            dsp.validate_filter_params("Elliptic", "Low-pass (LPF)", 4, 8000, 100.0, None, 5.0, 5.0)
        with pytest.raises(ValueError, match="greater than passband ripple"):
            dsp.validate_filter_params("Elliptic", "Low-pass (LPF)", 4, 8000, 100.0, None, 10.0, 5.0)

    def test_apply_filter_short_signal_padlen_error(self) -> None:
        # Order 10 band-stop has 10 SOS sections -> padlen = 3*(2*10 + 1) = 63, min_required = 64.
        # Use 60 samples (or order 10 BSF on 64 samples? 64 > 63 so use 50 samples).
        sr = 8000
        short_audio = dsp.AudioData(
            filename="short.wav",
            sample_rate=sr,
            original_channels=1,
            converted_to_mono=False,
            duration_sec=50 / sr,
            num_samples=50,
            samples=np.sin(2.0 * np.pi * 50.0 * np.arange(50) / sr),
        )
        with pytest.raises(ValueError, match="too short.*zero-phase filtering"):
            dsp.apply_filter(
                audio=short_audio,
                family="Butterworth",
                filter_type_key="Band-stop (BSF)",
                order=10,
                cutoff1_hz=45.0,
                cutoff2_hz=55.0,
            )


class TestDspInvariants:
    @pytest.mark.parametrize("family", dsp.FILTER_FAMILIES)
    def test_50hz_hum_suppression_and_zero_phase_alignment(self, family: str) -> None:
        sr = 8000
        dur = 2.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        clean_440 = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        hum_50 = 0.4 * np.sin(2.0 * np.pi * 50.0 * t)
        audio = dsp.AudioData(
            filename="hum_440.wav",
            sample_rate=sr,
            original_channels=1,
            converted_to_mono=False,
            duration_sec=dur,
            num_samples=n,
            samples=clean_440 + hum_50,
        )

        freqs, mag_before = dsp.compute_single_sided_fft(audio.samples, sr)
        filtered, _, params = dsp.apply_filter(
            audio=audio,
            family=family,
            filter_type_key="Band-stop (BSF)",
            order=4,
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
            rp_db=1.0,
            rs_db=40.0,
        )
        _, mag_after = dsp.compute_single_sided_fft(filtered, sr)
        metrics = dsp.measure_noise_reduction(
            freqs,
            mag_before,
            mag_after,
            target_freq_hz=50.0,
            btype=params["btype"],
            cutoff1_hz=params["cutoff1_hz"],
            cutoff2_hz=params["cutoff2_hz"],
        )

        # Verify exact CSC567 formula: (M_before - M_after) / M_before * 100
        expected_red = ((metrics["m_before"] - metrics["m_after"]) / metrics["m_before"]) * 100.0
        assert np.isclose(metrics["reduction_pct"], expected_red, rtol=1e-12)
        assert metrics["reduction_pct"] > 95.0
        assert metrics["attenuation_db"] is not None
        assert math.isfinite(metrics["attenuation_db"]) and metrics["attenuation_db"] > 26.0
        assert metrics["band_reduction_pct"] is not None and metrics["band_reduction_pct"] > 95.0
        # Flat-passband families preserve >95% (minor edge transient leakage on 2s tone);
        # even-order rp=1 dB families have effective zero-phase ripple 2*rp = 2 dB -> floor ~79.4%.
        min_pb = 95.0 if family in ("Butterworth", "Chebyshev II") else 78.0
        assert (
            metrics["passband_preservation_pct"] is not None
            and metrics["passband_preservation_pct"] > min_pb
        )

        # Zero-phase verification on middle segment (away from edge transients): lag == 0.
        sl = slice(sr // 2, n - sr // 2)
        corr = signal.correlate(filtered[sl], clean_440[sl], mode="full")
        lags = signal.correlation_lags(filtered[sl].size, clean_440[sl].size, mode="full")
        best_lag = int(lags[int(np.argmax(corr))])
        assert best_lag == 0

    @pytest.mark.parametrize("n_samples", [8000, 8001])
    def test_single_sided_fft_unit_cosine_amplitude_accuracy(self, n_samples: int) -> None:
        sr = 8000
        t = np.arange(n_samples, dtype=np.float64) / sr
        # Pick an exact FFT bin frequency so there is zero spectral leakage.
        bin_k = 100
        f0 = bin_k * sr / n_samples
        x = np.cos(2.0 * np.pi * f0 * t)

        freqs, mag = dsp.compute_single_sided_fft(x, sr)
        assert freqs.shape == mag.shape
        assert np.isclose(freqs[bin_k], f0)
        assert np.isclose(mag[bin_k], 1.0, atol=1e-12)
        # Other bins should be near zero.
        mask = np.ones_like(mag, dtype=bool)
        mask[bin_k] = False
        assert float(np.max(mag[mask])) < 1e-12

    def test_measure_noise_reduction_edge_cases(self) -> None:
        freqs = np.linspace(0.0, 1000.0, 101)
        zeros = np.zeros_like(freqs)
        ones = np.ones_like(freqs)

        # M_before == 0 -> reduction_pct and attenuation_db are None
        m_zero = dsp.measure_noise_reduction(freqs, zeros, zeros, target_freq_hz=50.0)
        assert m_zero["reduction_pct"] is None
        assert m_zero["attenuation_db"] is None

        # M_after == 0 with M_before > 0 -> 100% reduction and +inf dB attenuation
        m_inf = dsp.measure_noise_reduction(freqs, ones, zeros, target_freq_hz=50.0)
        assert np.isclose(m_inf["reduction_pct"], 100.0)
        assert math.isinf(m_inf["attenuation_db"]) and m_inf["attenuation_db"] > 0

        # Out-of-range target frequency rejected
        with pytest.raises(ValueError, match="Target noise frequency"):
            dsp.measure_noise_reduction(freqs, ones, ones, target_freq_hz=1500.0)


class TestCompareOrderAndFilenames:
    def test_safe_stem_and_make_output_filename(self) -> None:
        assert dsp.safe_stem("my audio (v1).wav") == "my_audio__v1_"
        assert dsp.safe_stem("   .wav") == "___"
        assert dsp.safe_stem("") == "audio"
        assert dsp.safe_stem(".wav") == "_wav"

        fname = dsp.make_output_filename(
            "demo file.wav", "Chebyshev I", "bandstop", 4, suffix="45-55hz_abc123"
        )
        assert fname == "demo_file_chebyshev_i_bandstop_ord4_45-55hz_abc123.wav"

        fname_no_suffix = dsp.make_output_filename("demo.wav", "Butterworth", "lowpass", 2)
        assert fname_no_suffix == "demo_butterworth_lowpass_ord2.wav"

    def test_compare_all_families(self, tmp_path: Path) -> None:
        audio = _make_hum_plus_tone_audio(sample_rate=8000, duration_sec=1.0)
        pre_fft = dsp.compute_single_sided_fft(audio.samples, audio.sample_rate)

        freqs, mag_before, results = dsp.compare_all_families(
            audio=audio,
            filter_type_key="Band-stop (BSF)",
            order=4,
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
            rp_db=1.0,
            rs_db=40.0,
            target_freq_hz=50.0,
            output_dir=tmp_path,
            normalize_output=True,
            precomputed_fft=pre_fft,
            filename_suffix="cmp_test",
        )
        assert freqs is pre_fft[0]
        assert mag_before is pre_fft[1]
        assert [r["family"] for r in results] == dsp.FILTER_FAMILIES
        for r in results:
            wav_p = Path(r["wav_path"])
            assert wav_p.is_file()
            assert wav_p.parent == tmp_path
            assert "cmp_test" in wav_p.name
            assert r["metrics"]["reduction_pct"] > 95.0
            assert "level_info" in r

    def test_run_order_experiment_with_precomputed_fft_output_dir_and_normalize(
        self, tmp_path: Path
    ) -> None:
        audio = _make_hum_plus_tone_audio(sample_rate=8000, duration_sec=1.0)
        pre_fft = dsp.compute_single_sided_fft(audio.samples, audio.sample_rate)

        freqs, mag_before, results = dsp.run_order_experiment(
            audio=audio,
            family="Butterworth",
            filter_type_key="Band-stop (BSF)",
            orders=[2, 4, 6],
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
            rp_db=1.0,
            rs_db=40.0,
            target_freq_hz=50.0,
            normalize_output=True,
            precomputed_fft=pre_fft,
            output_dir=tmp_path,
            filename_suffix="ord_test",
        )
        assert freqs is pre_fft[0]
        assert mag_before is pre_fft[1]
        assert [r["order"] for r in results] == [2, 4, 6]
        for r in results:
            wav_p = Path(r["wav_path"])
            assert wav_p.is_file()
            assert wav_p.parent == tmp_path
            assert "ord_test" in wav_p.name
            assert r["metrics"]["reduction_pct"] > 95.0
            assert "level_info" in r

        # Also test without output_dir (no wav_path key) and empty orders rejection.
        _, _, no_out_results = dsp.run_order_experiment(
            audio=audio,
            family="Butterworth",
            filter_type_key="Band-stop (BSF)",
            orders=[2, 4],
            cutoff1_hz=45.0,
            cutoff2_hz=55.0,
            rp_db=1.0,
            rs_db=40.0,
            target_freq_hz=50.0,
        )
        assert all("wav_path" not in r for r in no_out_results)

        with pytest.raises(ValueError, match="at least one filter order"):
            dsp.run_order_experiment(
                audio=audio,
                family="Butterworth",
                filter_type_key="Band-stop (BSF)",
                orders=[],
                cutoff1_hz=45.0,
                cutoff2_hz=55.0,
                rp_db=1.0,
                rs_db=40.0,
                target_freq_hz=50.0,
            )
