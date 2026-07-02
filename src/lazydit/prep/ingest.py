#!/usr/bin/env python3
"""
ingest.py — extract the analysis window's audio for ASR.

Extracts the configured window (default: the whole video) from the source as
16 kHz mono PCM WAV (a stable, ASR-friendly format), and records the window's
source-time offset so downstream word timestamps map back to the ORIGINAL video.
An end of 0 (or any non-positive value) means "to the end of the source".

Pure ffmpeg + stdlib.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from lazydit.core import workspace

# Defaults are intentionally generic so no private source path/id ships in the repo.
# Set LAZYDIT_SRC / LAZYDIT_FILE_ID (or pass --src / --file-id) to point at your own video.
FILE_ID = os.environ.get("LAZYDIT_FILE_ID", "video")
DEFAULT_SRC = os.environ.get("LAZYDIT_SRC", "")


def ffprobe_duration(path: str) -> float | None:
    """Return the media duration (s) via ffprobe, or None if it can't be read."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, check=True).stdout.strip()
        return float(out)
    except Exception:
        return None


def resolve_window_end(requested_end, src_dur):
    """Effective window end in seconds. A non-positive request (0 = whole video) resolves to the probed
    source duration; a request past the source is clamped back to it. When the duration is unknown
    (probe failed), a whole-video request becomes a large open bound so ffmpeg reads to EOF."""
    whole = requested_end is None or requested_end <= 0
    if src_dur is None:
        return 1e9 if whole else requested_end
    if whole or requested_end > src_dur:
        return src_dur
    return requested_end


def extract_window(src: str, start: float, end: float, out_wav: str, sr: int = 16000) -> None:
    """Extract [start, end) from src into a mono 16-bit PCM WAV at sr Hz via ffmpeg."""
    dur = end - start
    # Input seeking (-ss before -i) is fast and exact at start=0; -t bounds the window.
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{start}", "-i", src, "-t", f"{dur}",
           "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", out_wav]
    subprocess.run(cmd, check=True)


def main() -> int:
    """Extract the window WAV, clamp the end to source duration, and write window.json meta."""
    ap = argparse.ArgumentParser(description="Extract the analysis-window audio for ASR.")
    workspace.add_root_arg(ap)
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--file-id", default=FILE_ID)
    ap.add_argument("--start", type=float, default=0.0, help="window start in source seconds")
    ap.add_argument("--end", type=float, default=0, help="window end in source seconds (0 = whole video)")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    # Resolve data paths against the WORKSPACE root (not the code dir); subpath unchanged.
    args.out = args.out or workspace.out_dir(args.root, "asr")

    if not os.path.exists(args.src):
        print(f"ERROR: source not found: {args.src}", file=sys.stderr)
        return 1

    src_dur = ffprobe_duration(args.src)
    if src_dur is not None and args.end and args.end > src_dur:
        print(f"WARNING: window end {args.end}s > source duration {src_dur:.1f}s; clamping.", file=sys.stderr)
    end = resolve_window_end(args.end, src_dur)

    os.makedirs(args.out, exist_ok=True)
    out_wav = os.path.join(args.out, "window.wav")
    extract_window(args.src, args.start, end, out_wav, args.sr)

    wav_dur = ffprobe_duration(out_wav)
    meta = {
        "file_id": args.file_id,
        "source_path": args.src,
        "source_duration": src_dur,
        "window_start": args.start,        # add this to ASR (clip-relative) times -> source time
        "window_end": end,
        "audio_path": out_wav,
        "sample_rate": args.sr,
        "channels": 1,
        "audio_duration": wav_dur,
    }
    meta_path = os.path.join(args.out, "window.json")
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=2)

    dur_str = f"{wav_dur:.1f}s" if wav_dur is not None else "duration unknown (probe failed)"
    print(f"extracted {args.start:.0f}-{end:.0f}s -> {out_wav} ({dur_str} @ {args.sr} Hz mono)")
    print(f"meta: {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
