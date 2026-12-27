"""Generate a synthetic noisy WAV file for testing AudioNoiseReduction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def _synthesize_harmonic_signal(t: np.ndarray, duration_sec: float) -> np.ndarray:
    """Synthesize a gentle, smoothly enveloped signal in the ~220-880 Hz range."""
    # Pleasant 4-note cycle (A3, C#4, E4, A4) with gentle harmonics kept within 220-880 Hz.
    note_freqs = (220.0, 277.18, 329.63, 440.0)
    note_len = 0.5
    signal = np.zeros_like(t, dtype=np.float64)

    num_notes = max(1, int(np.ceil(duration_sec / note_len)))
    for idx in range(num_notes):
        start = idx * note_len
        end = min(duration_sec, (idx + 1) * note_len)
        mask = (t >= start) & (t < end)
        if not np.any(mask):
            continue

        local_t = t[mask] - start
        seg_len = max(end - start, 1e-6)
        phase = local_t / seg_len

        # Smooth raised-cosine fade in/out to avoid clicks between notes.
        env = np.sin(np.pi * np.clip(phase, 0.0, 1.0)) ** 0.75
        freq = note_freqs[idx % len(note_freqs)]

        tone = 0.65 * np.sin(2.0 * np.pi * freq * t[mask])
        if 2.0 * freq <= 880.0:
            tone += 0.25 * np.sin(2.0 * np.pi * (2.0 * freq) * t[mask])
        if 3.0 * freq <= 880.0:
            tone += 0.10 * np.sin(2.0 * np.pi * (3.0 * freq) * t[mask])

        signal[mask] += env * tone

    # Add a soft, slowly breathing warm pad (220 Hz + 330 Hz + 440 Hz) for continuity.
    lfo = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.25 * t)
    pad = (
        0.18 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
    ) * lfo

    clean = signal + pad
    clean_peak = float(np.max(np.abs(clean)))
    if clean_peak > 0.0:
        clean = clean * (0.45 / clean_peak)
    return clean


def generate_demo_wav(
    output_path: str | Path = "sample_noisy_audio.wav",
    duration_sec: float = 30.0,
    sample_rate: int = 16000,
    noise_freq_hz: float = 50.0,
    noise_amp: float = 0.35,
    seed: int = 42,
) -> Path:
    """Synthesize a demo 16-bit PCM WAV with mains hum and mild background hiss."""
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if noise_amp < 0:
        raise ValueError(f"noise_amp must be non-negative, got {noise_amp}")
    if noise_freq_hz < 0:
        raise ValueError(f"noise_freq_hz must be non-negative, got {noise_freq_hz}")

    num_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)

    clean = _synthesize_harmonic_signal(t, duration_sec=float(num_samples) / float(sample_rate))
    hum = noise_amp * np.sin(2.0 * np.pi * noise_freq_hz * t) if noise_freq_hz > 0 else 0.0

    rng = np.random.default_rng(seed)
    hiss = rng.normal(loc=0.0, scale=0.015, size=num_samples)

    mixed = clean + hum + hiss

    # Apply gentle edge fades (10 ms) when signal is long enough to avoid boundary clicks.
    fade_len = min(int(0.01 * sample_rate), num_samples // 10)
    if fade_len > 1:
        fade = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_len))
        mixed[:fade_len] *= fade
        mixed[-fade_len:] *= fade[::-1]

    peak = float(np.max(np.abs(mixed)))
    if peak > 0.0:
        mixed = mixed * (0.85 / peak)

    pcm16 = np.clip(np.round(mixed * 32767.0), -32768, 32767).astype(np.int16)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out_path, int(sample_rate), pcm16)
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic noisy WAV file for testing digital filters."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sample_noisy_audio.wav",
        help="Destination WAV file path (default: sample_noisy_audio.wav).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Duration in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--noise-freq",
        type=float,
        default=50.0,
        help="Mains hum noise frequency in Hz (default: 50.0).",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    out_path = generate_demo_wav(
        output_path=args.output,
        duration_sec=args.duration,
        sample_rate=args.sample_rate,
        noise_freq_hz=args.noise_freq,
    )
    print(
        f"Generated: {out_path} | sample_rate={args.sample_rate} Hz | "
        f"duration={args.duration:.2f} s | noise_freq={args.noise_freq:.1f} Hz"
    )


if __name__ == "__main__":
    main()
