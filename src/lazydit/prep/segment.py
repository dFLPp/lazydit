#!/usr/bin/env python3
"""
segment.py — build pause-bounded BEATS and idea-unit SEGMENTS from the real ASR transcript (stage ENTRY).

It turns word-level ASR output into inspectable editorial units; it makes NO keep/remove decisions
(that is the decision layer's job). Deterministic, stdlib-only.

Signals used (all general):
  beats    : word gaps, sentence-ending punctuation, ASR-chunk boundaries (weak).
  segments : long pause, medium pause after a completed sentence, a discourse marker
             from a configurable per-language lexicon at the start of a new sentence, and long
             silence (a big gap = a VAD-skipped silence) as a hard boundary.
  (Semantic-cohesion embeddings are deferred — not cheaply available without torch.)

The builders live in `segmentation`; the human report in `segment_report`. This module parses args,
loads the language lexicon, runs the builders, and writes the JSON outputs.

Input : out/asr/transcript.json   Output: out/segment/{beats,segments}.json + segmentation_report.md
"""
from __future__ import annotations

import argparse
import json
import os

from lazydit.core import workspace
from lazydit.core.language_profile import load_profile
from lazydit.prep.segment_report import write_report
from lazydit.prep.segmentation import (
    BEAT_PAUSE, MARKER_MIN_GAP, SEG_LONG_PAUSE, SEG_MED_PAUSE,
    attach_rms, build_beats, build_segments)


def main():
    """Read the transcript, build beats and segments, and write the JSON outputs plus report."""
    here = os.path.dirname(os.path.abspath(__file__))  # only for human-readable relpath display below
    ap = argparse.ArgumentParser(description="Build beats and idea-segments from the ASR transcript.")
    workspace.add_root_arg(ap)
    workspace.add_lang_arg(ap)
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    # The discourse-marker lexicon comes from the language profile and is passed into the builders.
    markers = load_profile(args.lang).discourse_markers
    # Resolve data paths against the WORKSPACE root (not the code dir); subpaths unchanged.
    args.transcript = args.transcript or workspace.out_dir(args.root, "asr", "transcript.json")
    args.out = args.out or workspace.out_dir(args.root, "segment")

    tr = json.load(open(args.transcript, encoding="utf-8"))
    file_id = tr["file_id"]
    words = tr["words"]
    os.makedirs(args.out, exist_ok=True)

    beats = build_beats(words, file_id)
    segments = build_segments(beats, file_id, markers)

    # ADDITIVE: fold the prep loudness envelope (out/asr/rms.json, written by the VAD step) into
    # segments as mean_rms/peak_rms — a delivery signal the text transcript erases. Guarded: a
    # missing/broken envelope degrades to no loudness fields (segments unchanged).
    rms_path = os.path.join(os.path.dirname(args.transcript), "rms.json")
    if os.path.exists(rms_path):
        try:
            rj = json.load(open(rms_path, encoding="utf-8"))
            attach_rms(segments, rj.get("values") or [], float(rj.get("frame_s") or 0.0),
                       float(rj.get("window_start") or 0.0))
            print(f"loudness: attached mean/peak RMS from {len(rj.get('values') or [])} frames")
        except Exception as e:
            print(f"[segment] loudness envelope skipped: {str(e)[:200]}")

    json.dump({"file_id": file_id, "params": {
        "beat_pause": BEAT_PAUSE, "seg_long_pause": SEG_LONG_PAUSE,
        "seg_med_pause": SEG_MED_PAUSE, "marker_min_gap": MARKER_MIN_GAP},
        "beats": beats}, open(os.path.join(args.out, "beats.json"), "w", encoding="utf-8"),
        indent=2, ensure_ascii=False)
    json.dump({"file_id": file_id, "segments": segments},
              open(os.path.join(args.out, "segments.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    write_report(args.out, tr, beats, segments)

    print(f"beats: {len(beats)}  segments: {len(segments)}  "
          f"(from {len(words)} words / {len(tr['chunks'])} Whisper chunks)")
    print(f"-> {os.path.relpath(args.out, here)}/{{beats,segments}}.json + segmentation_report.md")


if __name__ == "__main__":
    main()
