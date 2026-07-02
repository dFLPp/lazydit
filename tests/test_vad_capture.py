#!/usr/bin/env python3
"""Standalone test for the additive VAD-capture helper in lazydit.prep.asr.

Synthesizes ~1.5s of 16k mono audio (silence | speech-like tone | silence) entirely in numpy
(no file, no ffmpeg, no network) and asserts speech_silence_intervals returns ~one speech
interval near the middle plus the silence complement, in SOURCE seconds.

If faster_whisper / onnxruntime cannot import or the VAD model is unavailable, prints SKIP
and exits 0 (offline environments without the bundled model must not fail this stage).

Run: .venv/bin/python tests/test_vad_capture.py
"""
import math
import os
import sys

import numpy as np

# make src/ importable when run from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


SIL = 0.5   # seconds of silence on each side
TONE = 0.6  # seconds of speech-like signal in the middle


def synth():
    """silence | speech-like tone | silence at 16k mono float32 (see SIL/TONE)."""
    sr = 16000
    n = lambda d: int(d * sr)
    rng = np.random.default_rng(0)
    sil_a = np.zeros(n(SIL), dtype=np.float32)
    sil_b = np.zeros(n(SIL), dtype=np.float32)
    t = np.arange(n(TONE)) / sr
    f0 = 140.0
    sig = np.zeros_like(t)
    for h in range(1, 8):  # harmonic stack ~ voiced speech
        sig += (1.0 / h) * np.sin(2 * math.pi * f0 * h * t)
    env = 0.5 + 0.5 * np.sin(2 * math.pi * 5 * t)  # syllable-rate amplitude modulation
    sig = sig * env
    sig = sig / np.max(np.abs(sig)) * 0.6
    sig = (sig + 0.01 * rng.standard_normal(t.shape)).astype(np.float32)
    audio = np.concatenate([sil_a, sig, sil_b])
    return sr, audio


def main() -> int:
    # lazydit's own re-export: a failure here (e.g. a broken import chain) is a REAL regression, not an
    # environment skip, so it must FAIL loudly rather than being swallowed by a broad except.
    from lazydit.prep.asr import speech_silence_intervals

    try:
        from faster_whisper.vad import VadOptions
    except Exception as e:
        # missing faster_whisper / onnxruntime -> not a failure of this stage
        print(f"SKIP: VAD import unavailable: {str(e)[:200]}")
        return 0

    sr, audio = synth()
    total = len(audio) / sr  # ~1.6s clip
    offset = 10.0            # pretend the window started at 10s of the source
    window_end = offset + total

    # Defaults (min_silence 2000ms, pad 400ms) won't split sub-2s margins on this tiny synthetic
    # clip; use short-clip-appropriate options. Production uses the engine defaults (VadOptions()).
    opts = VadOptions(min_silence_duration_ms=100, speech_pad_ms=30, min_speech_duration_ms=0)

    try:
        speech, silence = speech_silence_intervals(audio, sr, offset, window_end, vad_options=opts)
    except (ImportError, ModuleNotFoundError, OSError) as e:
        # missing onnxruntime / bundled silero model -> not a failure of this stage. Anything else
        # (TypeError, KeyError, AssertionError, ...) is a bug in lazydit's own interval math and must FAIL.
        print(f"SKIP: VAD model/import unavailable: {str(e)[:200]}")
        return 0

    ok = True

    # exactly one speech interval expected
    if len(speech) != 1:
        print(f"FAIL: expected 1 speech interval, got {len(speech)}: {speech}")
        ok = False
    else:
        s = speech[0]
        # the tone sits in source seconds [offset+SIL, offset+SIL+TONE]; VAD padding widens it a bit
        mid = (s["start"] + s["end"]) / 2
        expected_mid = offset + SIL + TONE / 2  # center of the tone
        if not (offset < s["start"] and s["end"] < window_end):
            print(f"FAIL: speech interval not strictly inside the silent margins: {s} (window {offset}-{window_end})")
            ok = False
        if abs(mid - expected_mid) > 0.35:
            print(f"FAIL: speech midpoint {mid:.3f} not near tone center {expected_mid:.3f}")
            ok = False
        if not (0.3 <= (s["end"] - s["start"]) <= TONE + 1.0):
            print(f"FAIL: speech duration {(s['end']-s['start']):.3f}s out of expected range")
            ok = False

    # silence = complement within [offset, window_end]: expect leading + trailing gaps
    if speech:
        if len(silence) != 2:
            print(f"FAIL: expected 2 silence intervals (lead+trail), got {len(silence)}: {silence}")
            ok = False
        else:
            lead, trail = silence
            if abs(lead["start"] - offset) > 1e-6:
                print(f"FAIL: leading silence must start at window_start {offset}, got {lead['start']}")
                ok = False
            if abs(trail["end"] - window_end) > 1e-6:
                print(f"FAIL: trailing silence must end at window_end {window_end}, got {trail['end']}")
                ok = False
            # complement must abut the speech interval exactly
            sp = speech[0]
            if abs(lead["end"] - sp["start"]) > 1e-6 or abs(trail["start"] - sp["end"]) > 1e-6:
                print(f"FAIL: silence does not abut speech: silence={silence} speech={sp}")
                ok = False

    # no interval may leave the window
    for iv in speech + silence:
        if iv["start"] < offset - 1e-6 or iv["end"] > window_end + 1e-6 or iv["end"] <= iv["start"]:
            print(f"FAIL: interval out of window or non-positive: {iv}")
            ok = False

    if ok:
        print(f"PASS: speech={speech} silence={silence}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
