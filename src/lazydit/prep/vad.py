#!/usr/bin/env python3
"""vad.py — Silero VAD capture for the prep stage.

Computes speech/silence boundaries on the same 16k mono audio the ASR engine transcribed and writes the
shared out/asr/vad.json contract that the gaps stage and the editorial non-speech trim consume. Pure
interval math plus one fully-guarded file write — never crashes, never touches the network.
"""
from __future__ import annotations

import json
import os
import sys


def speech_silence_intervals(samples, sampling_rate: int, offset: float, window_end: float,
                             vad_options=None):
    """Pure function: given a 1-D float32 mono waveform, return (speech, silence) interval lists in
    SOURCE seconds. Speech intervals come from Silero VAD (sample indices -> clip seconds -> +offset);
    silence is the complement within [offset, window_end]. No file/network/ffmpeg — caller supplies the
    array. Returns sorted, non-overlapping intervals.
    vad_options defaults to faster-whisper's own VadOptions() (unchanged engine behavior)."""
    from faster_whisper.vad import get_speech_timestamps, VadOptions  # may raise -> caller guards

    if vad_options is None:
        vad_options = VadOptions()
    ts = get_speech_timestamps(samples, vad_options, sampling_rate=sampling_rate)
    speech = []
    for s in ts:
        a = s["start"] / sampling_rate + offset
        b = s["end"] / sampling_rate + offset
        if b > a:
            speech.append({"start": round(a, 3), "end": round(b, 3)})
    speech.sort(key=lambda iv: iv["start"])
    # silence = complement of speech within the window [offset, window_end]
    silence = []
    cursor = offset
    for iv in speech:
        if iv["start"] > cursor:
            silence.append({"start": round(cursor, 3), "end": round(iv["start"], 3)})
        cursor = max(cursor, iv["end"])
    if window_end > cursor:
        silence.append({"start": round(cursor, 3), "end": round(window_end, 3)})
    return speech, silence


def rms_envelope(samples, sampling_rate: int, frame_s: float = 0.05):
    """Coarse loudness envelope: per-frame RMS over `frame_s` windows, normalized to the window's
    robust peak (99th percentile) into 0..1 relative loudness. numpy array in, plain float list out
    (JSON-safe). Empty audio -> []. This is the delivery-quality signal the text-only transcript
    erases — a low-loudness take reads as mumbled/quiet, which the retake judgment hinges on."""
    import numpy as np
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return []
    hop = max(1, int(round(frame_s * sampling_rate)))
    n = x.size // hop
    if n == 0:
        return [round(float(np.sqrt(np.mean(x * x))), 3)]
    frames = x[:n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.percentile(rms, 99)) if rms.size else 0.0
    if peak <= 1e-9:
        return [0.0] * int(n)
    norm = np.clip(rms / peak, 0.0, 1.0)
    return [round(float(v), 3) for v in norm]


def capture_vad(audio_path: str, file_id: str, offset: float, window_end: float, out_dir: str,
                sampling_rate: int = 16000):
    """ADDITIVE: extract Silero VAD speech/silence boundaries on the same 16k mono audio the engine
    just transcribed and write out/asr/vad.json (shared prep contract) plus out/asr/rms.json (the
    loudness envelope used to annotate segments for the decide pass). Fully guarded: if the VAD
    import or model is unavailable, print a warning and skip — never crash, never touch the network."""
    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions
        samples = decode_audio(audio_path, sampling_rate=sampling_rate)
        # Editorial tuning (NOT the ASR-prefilter default): detect the SHORT inter-phrase pauses that
        # are the real silence/dead-air trim targets. The engine default (min_silence 2000ms / pad
        # 400ms) collapses dense continuous speech into one blob with ~no silence — useless for editing.
        opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=100)
        speech, silence = speech_silence_intervals(samples, sampling_rate, offset, window_end, opts)
    except Exception as e:  # missing onnxruntime, model load failure, decode failure, ...
        print(f"[asr] VAD capture skipped (unavailable): {str(e)[:200]}", file=sys.stderr)
        return
    payload = {
        "file_id": file_id, "sampling_rate": sampling_rate, "window_start": round(offset, 3),
        "speech_intervals": speech, "silence_intervals": silence,
    }
    json.dump(payload, open(os.path.join(out_dir, "vad.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"[asr] vad.json: {len(speech)} speech / {len(silence)} silence intervals")

    # ADDITIVE loudness envelope (its own guarded write so an RMS/numpy hiccup never loses vad.json).
    try:
        frame_s = 0.05
        env = rms_envelope(samples, sampling_rate, frame_s)
        json.dump({"file_id": file_id, "window_start": round(offset, 3),
                   "frame_s": frame_s, "values": env},
                  open(os.path.join(out_dir, "rms.json"), "w", encoding="utf-8"))
        print(f"[asr] rms.json: {len(env)} loudness frames ({frame_s * 1000:.0f}ms)")
    except Exception as e:
        print(f"[asr] loudness envelope skipped: {str(e)[:200]}", file=sys.stderr)
