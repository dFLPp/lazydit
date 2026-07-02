#!/usr/bin/env python3
"""
asr.py — local ASR with word-level timestamps over the ingested window (stage ENTRY POINT).

Primary backend: faster-whisper (CTranslate2), int8, word_timestamps=True.
  * Local only. No cloud.
  * Device/model fallback ladder (GPU->CPU; large-v3->large-v3-turbo->medium->small) so a 4 GB GPU,
    a missing cuDNN, or an OOM degrades gracefully instead of blocking the project.
  * VAD prefilter OFF by default (--asr-vad): faster-whisper's VAD drops quiet/disfluent speech
    (stutters, false starts) this editor must SEE, so we transcribe everything; vad.json silence is
    still captured separately for trimming. --asr-vad on restores the silence-skipping prefilter.
  * Forced alignment (WhisperX/wav2vec2) is intentionally NOT used here — faster-whisper's
    word timestamps are good enough to validate quality now; alignment is a later upgrade.

This module is the thin stage entry point (arg parsing + orchestration + transcript.json). The pieces
live in focused siblings: the device/model ladder + record-shaping in `asr_backend`, Silero VAD capture
in `vad`, and the human report in `asr_report`.

Outputs out/asr/transcript.json (word timestamps in ORIGINAL source time) and
out/asr/asr_report.md (for human sanity-check only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from lazydit.core import workspace
from lazydit.core.language_profile import load_profile
from lazydit.prep.asr_backend import build_records, transcribe
from lazydit.prep.asr_report import mmss, write_failure_report, write_success_report
from lazydit.prep.vad import capture_vad, speech_silence_intervals  # noqa: F401 (stable re-export surface)


def main() -> int:
    """Transcribe the window, emit transcript.json (source-time word records) and a human report."""
    here = os.path.dirname(os.path.abspath(__file__))  # only for human-readable relpath display below
    ap = argparse.ArgumentParser(description="Local ASR with word timestamps over the ingested window.")
    workspace.add_root_arg(ap)
    workspace.add_lang_arg(ap)
    ap.add_argument("--window", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=os.environ.get("ASR_MODEL", "large-v3"))
    ap.add_argument("--language", default=None)
    ap.add_argument("--device", default=os.environ.get("ASR_DEVICE", "auto"))
    ap.add_argument("--asr-vad", choices=["auto", "on", "off"], default=os.environ.get("ASR_VAD", "off"),
                    help="in-transcriber VAD prefilter. DEFAULT off: faster-whisper's VAD drops quiet/"
                         "disfluent speech (stutters, false starts, fumbled restarts) — exactly the retakes "
                         "this editor must see — so we transcribe everything (silence is trimmed separately "
                         "via vad.json). 'on'/'auto' restore the silence-skipping prefilter")
    args = ap.parse_args()
    # Whisper language: explicit --language, else $ASR_LANG, else the profile's ASR code (e.g. pt).
    args.language = args.language or os.environ.get("ASR_LANG") or load_profile(args.lang).asr_language
    # Resolve data paths against the WORKSPACE root (not the code dir); subpaths unchanged.
    args.window = args.window or workspace.out_dir(args.root, "asr", "window.json")
    args.out = args.out or workspace.out_dir(args.root, "asr")

    meta = json.load(open(args.window, encoding="utf-8"))
    file_id = meta["file_id"]
    offset = float(meta["window_start"])     # clip-relative time + offset = source time
    win_start, win_end = float(meta["window_start"]), float(meta["window_end"])
    audio = meta["audio_path"]
    os.makedirs(args.out, exist_ok=True)

    print(f"[asr] window {mmss(win_start)}-{mmss(win_end)}  model={args.model} device={args.device} lang={args.language}")
    print(f"[asr] audio={audio}  (first model load may download weights — this can take minutes)")

    try:
        segs, info, used, attempts, vad_used, runtime = transcribe(
            audio, args.language, args.model, args.device, args.asr_vad)
    except Exception as e:
        write_failure_report(args.out, meta, str(e), [])
        print(f"[asr] FAILED: {e}", file=sys.stderr)
        return 2

    used_device, used_model, used_compute = used
    # "fell back from requested" = we did not transcribe with exactly what was asked for. Honest signal
    # from the attempt log (any failed load/transcribe/VAD step) + the explicit-CUDA miss, with NO second
    # cuda_count() probe — re-reading it here could differ from what build_candidates saw and mislabel.
    fellback = (used_model != args.model) or bool(attempts) or (
        args.device == "cuda" and used_device != "cuda")

    words, chunks = build_records(segs, file_id, offset, win_end)
    transcript = {
        "file_id": file_id, "source_path": meta["source_path"],
        "window_start": win_start, "window_end": win_end,
        "asr": {
            "backend": "faster-whisper", "model": used_model, "device": used_device,
            "compute_type": used_compute, "language": args.language,
            "language_probability": round(getattr(info, "language_probability", 0.0), 4),
            "word_timestamps": len(words) > 0, "forced_alignment": False,
            "vad_filter": vad_used, "fallbacks": attempts, "runtime_s": round(runtime, 1),
        },
        "chunks": chunks, "words": words,
    }
    json.dump(transcript, open(os.path.join(args.out, "transcript.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    # ADDITIVE: capture Silero VAD speech/silence boundaries (prep contract out/asr/vad.json).
    # Does not alter transcript.json or word ids; guarded so a missing VAD model only warns.
    capture_vad(audio, file_id, offset, win_end, args.out)
    write_success_report(args.out, transcript, fellback)

    window_seconds = max(1e-9, win_end - win_start)
    coverage = sum(c["end"] - c["start"] for c in chunks) / window_seconds
    print(f"[asr] done: {len(words)} words, {len(chunks)} chunks, coverage {coverage:.0%}, "
          f"runtime {round(runtime,1)}s, used {used_device}/{used_model}/{used_compute}")
    print(f"[asr] transcript: {os.path.relpath(os.path.join(args.out,'transcript.json'), here)}")
    print(f"[asr] report:     {os.path.relpath(os.path.join(args.out,'asr_report.md'), here)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
