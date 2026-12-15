#!/usr/bin/env python3
"""
Regression tests: the output must have the same quality as the input.

Checks:
- Sample rate, channel count, bit depth, container and length are preserved.
- The level, the spectrum and the noise floor are not changed audibly.
- Float and 24-bit WAV files pass the metadata stage bit-exact.
- Chunked processing and peak suppression do not change normal audio.

Run:  python test_quality_preservation.py      (or: pytest test_quality_preservation.py)
"""

import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ai_audio_fingerprint_remover as remover  # noqa: E402
from audio_processing_fixes import (  # noqa: E402
    AudioQualityEnhancer,
    WatermarkRemovalFixes,
    smooth_time_warp,
)

logging.disable(logging.WARNING)

TAIL_DBFS = -110.0  # level of the quiet tail: below the 16-bit noise floor


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-20))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def music_like(sr, duration=10.0, channels=2, seed=0):
    """Notes that start, stop and decay, plus drum-like noise bursts.

    The last second is a 1 kHz tone at -110 dBFS. A 16-bit output cannot hold
    it, so it shows loss of bit depth and added noise.
    """
    rng = np.random.default_rng(seed)
    n = int(sr * duration)
    t = np.arange(n) / sr
    x = np.zeros(n)
    scale = 110 * 2 ** (np.array([0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24]) / 12)
    note_len = int(0.25 * sr)
    for start in range(0, n - note_len, note_len // 2):
        f0 = rng.choice(scale) * rng.choice([1, 2, 4])
        length = int(note_len * rng.uniform(0.6, 2.0))
        seg = slice(start, min(start + length, n))
        tt = t[seg] - t[start]
        env = np.exp(-tt / rng.uniform(0.08, 0.4)) * np.minimum(tt / 0.005, 1.0)
        for h in range(1, 9):
            if f0 * h < 0.45 * sr:
                x[seg] += env * np.sin(2 * np.pi * f0 * h * tt + rng.uniform(0, 6)) / h ** 1.3
    for k in range(int(duration * 2)):
        i = int((k / 2 + 0.11) * sr)
        m = int(0.04 * sr)
        if i + m < n:
            x[i:i + m] += 2 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.006 * sr))
    x = 0.5 * x / np.max(np.abs(x))
    x[-sr:] = 10 ** (TAIL_DBFS / 20) * np.sin(2 * np.pi * 1000 * t[-sr:])
    if channels == 1:
        return x
    return np.stack([x, 0.8 * np.roll(x, 23) + 0.1 * x], axis=1)


def band_levels_db(x, sr):
    """Level in octave bands from 63 Hz to 0.4 * sample rate."""
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    out = []
    centre = 62.5
    while centre * np.sqrt(2) < 0.4 * sr:
        mask = (freqs >= centre / np.sqrt(2)) & (freqs < centre * np.sqrt(2))
        out.append(10 * np.log10(np.sum(spectrum[mask]) + 1e-30))
        centre *= 2
    return np.array(out)


def process(tmp, name, ext, sr, subtype, channels, level, duration=10.0):
    src = os.path.join(tmp, f"{name}.{ext}")
    dst = os.path.join(tmp, f"{name}_{level}.{ext}")
    sf.write(src, music_like(sr, duration, channels), sr, subtype=subtype)
    remover.process_audio(src, dst, level=level)
    return src, dst


CASES = [
    # name, extension, sample rate, subtype, channels
    ("wav16_44k", "wav", 44100, "PCM_16", 2),
    ("wav24_48k", "wav", 48000, "PCM_24", 2),
    ("wav24_96k", "wav", 96000, "PCM_24", 2),
    ("wav24_192k_mono", "wav", 192000, "PCM_24", 1),
    ("wavf32_48k", "wav", 48000, "FLOAT", 2),
    ("flac24_96k", "flac", 96000, "PCM_24", 2),
    ("flac16_44k_mono", "flac", 44100, "PCM_16", 1),
    ("aiff24_48k", "aiff", 48000, "PCM_24", 2),
]


def test_format_and_quality_preserved():
    tmp = tempfile.mkdtemp()
    failures = []
    try:
        for name, ext, sr, subtype, channels in CASES:
            for level in ("gentle", "moderate", "aggressive", "extreme"):
                if level in ("moderate", "extreme") and name not in ("wav24_96k", "wav16_44k"):
                    continue  # keep the run time short
                src, dst = process(tmp, name, ext, sr, subtype, channels, level)
                a, b = sf.info(src), sf.info(dst)
                x, _ = sf.read(src, dtype="float64", always_2d=True)
                y, _ = sf.read(dst, dtype="float64", always_2d=True)

                body_x, body_y = x[:-sr, 0], y[:-sr, 0]
                gain = db(rms(body_y)) - db(rms(body_x))
                win = sr // 5
                k = len(body_x) // win
                short = db(np.sqrt(np.mean(body_y[:k * win].reshape(k, win) ** 2, axis=1))) - \
                    db(np.sqrt(np.mean(body_x[:k * win].reshape(k, win) ** 2, axis=1)))
                bands = band_levels_db(body_y, sr) - band_levels_db(body_x, sr)
                tail = db(rms(y[-sr // 2:, 0]))
                peak = float(np.max(np.abs(y)))

                print(f"{name:16s} {level:10s} {a.samplerate}/{a.subtype} -> {b.samplerate}/{b.subtype} | "
                      f"gain {gain:+.2f} dB | 200 ms level {short.min():+.2f}..{short.max():+.2f} dB | "
                      f"octave bands {bands.min():+.2f}..{bands.max():+.2f} dB | tail {tail:.1f} dBFS")

                def check(ok, message):
                    if not ok:
                        failures.append(f"{name}/{level}: {message}")

                check((b.samplerate, b.channels, b.subtype, b.format, b.frames) ==
                      (a.samplerate, a.channels, a.subtype, a.format, a.frames),
                      f"format changed: {a} -> {b}")
                check(abs(gain) < 0.5, f"overall level changed by {gain:+.2f} dB")
                check(short.min() > -1.5 and short.max() < 1.5,
                      f"short-term level changed by {short.min():+.2f}..{short.max():+.2f} dB")
                # The cut in detected watermark bands is deliberate and grows
                # with the level (1.5 dB at gentle to 9 dB at extreme).
                band_limit = {"gentle": 0.5, "moderate": 1.0, "aggressive": 1.5, "extreme": 2.5}[level]
                check(np.max(np.abs(bands)) < band_limit,
                      f"octave band levels changed more than {band_limit} dB: {np.round(bands, 2)}")
                check(peak <= 1.0, f"output clips (peak {peak:.3f})")
                if subtype != "PCM_16":
                    # A 16-bit output would put the noise floor near -98 dBFS
                    check(tail < TAIL_DBFS + 6, f"noise floor raised: tail at {tail:.1f} dBFS")
                else:
                    check(tail < -90, f"noise floor raised: tail at {tail:.1f} dBFS")
    finally:
        shutil.rmtree(tmp)
    assert not failures, "\n".join(failures)


def test_metadata_stage_is_bit_exact():
    tmp = tempfile.mkdtemp()
    try:
        for subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
            src = os.path.join(tmp, f"in_{subtype}.wav")
            out = os.path.join(tmp, f"out_{subtype}.wav")
            sf.write(src, music_like(48000, 3.0), 48000, subtype=subtype)
            remover.clean_metadata_comprehensive(src, out)
            x, _ = sf.read(src, dtype="float64")
            y, _ = sf.read(out, dtype="float64")
            assert sf.info(out).subtype == subtype, f"{subtype}: subtype changed to {sf.info(out).subtype}"
            assert np.array_equal(x, y), f"{subtype}: samples changed in the metadata stage"
    finally:
        shutil.rmtree(tmp)


def test_write_audio_keeps_exact_pcm_samples():
    """Audio that is already exact 16-bit PCM is written without dither."""
    tmp = tempfile.mkdtemp()
    try:
        src = os.path.join(tmp, "in.wav")
        out = os.path.join(tmp, "out.wav")
        sf.write(src, music_like(44100, 2.0), 44100, subtype="PCM_16")
        audio, sr, fmt = remover.read_audio(src)
        remover.write_audio(out, audio, sr, fmt)
        x, _ = sf.read(src, dtype="int16")
        y, _ = sf.read(out, dtype="int16")
        assert np.array_equal(x, y)
    finally:
        shutil.rmtree(tmp)


def test_mp3_bitrate_not_reduced():
    if "MP3" not in sf.available_formats():
        print("MP3 not supported by this libsndfile; skipped")
        return
    from mutagen.mp3 import MP3
    tmp = tempfile.mkdtemp()
    try:
        for level_in, kbps in ((0.0, 320), (0.44, 192), (0.667, 128)):
            src = os.path.join(tmp, f"in_{kbps}.mp3")
            dst = os.path.join(tmp, f"out_{kbps}.mp3")
            sf.write(src, music_like(44100, 6.0), 44100, format="MP3",
                     compression_level=level_in, bitrate_mode="CONSTANT")
            source_kbps = MP3(src).info.bitrate / 1000
            remover.process_audio(src, dst, level="gentle")
            out_kbps = MP3(dst).info.bitrate / 1000
            print(f"mp3 {source_kbps:.0f} kbps -> {out_kbps:.0f} kbps, "
                  f"{sf.info(src).samplerate} -> {sf.info(dst).samplerate} Hz")
            assert out_kbps >= source_kbps - 1, f"bitrate reduced: {source_kbps} -> {out_kbps}"
            assert sf.info(dst).samplerate == sf.info(src).samplerate
            assert sf.info(dst).channels == sf.info(src).channels
    finally:
        shutil.rmtree(tmp)


def test_chunked_processing_is_transparent():
    sr = 48000
    processor = remover.AudioProcessor(remover.ProcessingConfig())
    x = music_like(sr, 75.0, channels=1)
    y = processor.process_large_audio_chunked(x.copy(), sr, lambda audio, rate: audio.copy())
    assert len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-9, f"chunk boundaries change the audio by {np.max(np.abs(y - x)):.3g}"


def test_peak_suppression_leaves_music_alone_and_removes_carrier():
    sr = 48000
    x = music_like(sr, 10.0, channels=1)[:-sr]
    y = WatermarkRemovalFixes.suppress_repeating_watermark_peaks(x, sr)
    residual = db(rms(y - x)) - db(rms(x))
    print(f"peak suppression on music: residual {residual:.1f} dB")
    assert residual < -60, f"peak suppression changed normal music (residual {residual:.1f} dB)"

    t = np.arange(len(x)) / sr
    carrier = 0.01 * np.sin(2 * np.pi * 15500 * t)
    z = WatermarkRemovalFixes.suppress_repeating_watermark_peaks(x + carrier, sr)

    def tone_level(sig):
        return db(abs(np.sum(sig * np.exp(-2j * np.pi * 15500 * t))) / len(sig) * 2)

    reduction = tone_level(x + carrier) - tone_level(z)
    print(f"peak suppression on a constant 15.5 kHz carrier: -{reduction:.1f} dB")
    assert reduction > 10, f"carrier reduced by only {reduction:.1f} dB"


def test_time_warp_and_saturation_are_clean():
    sr = 96000
    t = np.arange(sr * 6) / sr
    for freq in (1000, 20000, 40000):
        tone = 0.5 * np.sin(2 * np.pi * freq * t)
        warped = smooth_time_warp(tone, sr, 0.008, seed=3)
        change = db(rms(warped[sr:-sr])) - db(rms(tone[sr:-sr]))
        assert abs(change) < 0.05, f"time warp changed the level at {freq} Hz by {change:+.3f} dB"
    assert len(warped) == len(tone)

    tone = 0.5 * np.sin(2 * np.pi * 1000 * t)
    saturated = AudioQualityEnhancer.harmonic_enhancement(tone, sr, 0.02)
    distortion = db(rms(saturated - tone * np.dot(saturated, tone) / np.dot(tone, tone))) - db(rms(tone))
    print(f"saturation at the 'extreme' amount: distortion {distortion:.1f} dB")
    assert distortion < -60, f"saturation distortion too high: {distortion:.1f} dB"


def test_no_pitch_drift_by_default():
    """Without --timing-drift, stages 3 and 4 must be a null-test match."""
    sr = 48000
    audio = np.ascontiguousarray(np.atleast_2d(music_like(sr, 10.0, 2).T))

    def residual(drift):
        config = remover.ProcessingConfig.get_profile("moderate")
        config.enable_timing_drift = drift
        detector = remover.AudioFingerprint(config=config)
        out, _ = remover.normalize_ai_patterns_array(audio, sr, detector)
        out = remover.apply_timing_variations_array(out, sr, config)
        return db(rms(out - audio)) - db(rms(audio))

    assert not remover.ProcessingConfig.get_profile("moderate").enable_timing_drift
    off, on = residual(False), residual(True)
    print(f"stages 3+4 residual: drift off {off:.1f} dB, drift on {on:.1f} dB")
    assert off < -50, f"default processing changes the audio too much: {off:.1f} dB"
    assert on > off + 10, "the timing drift switch has no effect"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}\n")
        except AssertionError as error:
            failed += 1
            print(f"FAIL {test.__name__}\n{error}\n")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
