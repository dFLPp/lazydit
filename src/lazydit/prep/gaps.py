#!/usr/bin/env python3
"""
gaps.py — inter-segment GAP candidates.

A gap is the time between two consecutive segments (plus the leading/trailing window edges).
Inter-segment silence lives here, not inside any segment. Each gap records, from the Silero VAD
(out/asr/vad.json), how much of it is non-speech and whether any speech overlaps it, so the policy /
timeline can drop dead-air gaps and keep ones that carry speech. If vad.json is absent (VAD
unavailable), gaps are still emitted but conservatively marked not-removable rather than crashing.

Reads out/segment/segments.json + out/asr/{window,vad}.json.  Out: out/signals/gap_candidates.json
"""
from __future__ import annotations

import argparse
import json
import os

from lazydit.core import workspace


def mmss(t):
    """Format seconds as m:ss (clamped at 0) for human-readable timestamps."""
    t = max(0.0, float(t)); return f"{int(t // 60)}:{int(t % 60):02d}"


def main():
    """Build inter-segment gap candidates with VAD silence stats and a removable-by-default flag."""
    ap = argparse.ArgumentParser(description="Build inter-segment gap candidates from segments + VAD.")
    workspace.add_root_arg(ap)
    args = ap.parse_args()
    root = args.root  # workspace root; out/... targets the workspace, not the code dir
    meta = json.load(open(os.path.join(root, "out/asr/window.json"), encoding="utf-8"))
    segs = json.load(open(os.path.join(root, "out/segment/segments.json"), encoding="utf-8"))["segments"]
    file_id = meta["file_id"]
    w0, w1 = float(meta["window_start"]), float(meta["window_end"])

    # Silence/speech come from the Silero VAD contract (out/asr/vad.json). If it is absent (VAD
    # unavailable on this machine), still emit the gaps but with no silence info, so they default to
    # not-removable (conservative, review-first) rather than crashing.
    vad_path = os.path.join(root, "out/asr/vad.json")
    vad = json.load(open(vad_path, encoding="utf-8")) if os.path.exists(vad_path) else None
    vad_speech = sorted(((float(iv["start"]), float(iv["end"])) for iv in vad["speech_intervals"]),
                        key=lambda x: x[0]) if vad else []
    vad_silence = sorted(((float(iv["start"]), float(iv["end"])) for iv in vad["silence_intervals"]),
                         key=lambda x: x[0]) if vad else []

    segs = sorted(segs, key=lambda s: s["start"])
    # build [prev_end, next_start) gaps (>= 0.20s), incl. the leading/trailing window edges
    raw = []
    prev_end = w0
    prev_id = "window-start"
    for s in segs:
        if s["start"] - prev_end >= 0.20:
            raw.append((prev_end, s["start"], prev_id, s["id"]))
        # advance the boundary only when this segment actually extends it, so prev_id always names the
        # segment that OWNS prev_end. A nested segment (end <= prev_end) must not steal attribution from
        # its enclosing segment, or the next gap's prev_segment points at the wrong (inner) take.
        if s["end"] > prev_end:
            prev_end = s["end"]
            prev_id = s["id"]
    if w1 - prev_end >= 0.20:
        raw.append((prev_end, w1, prev_id, "window-end"))

    def iv_seconds(a, b, ivs):
        """Total seconds of the (start,end) intervals overlapping [a,b]."""
        return sum(max(0.0, min(b, e) - max(a, s)) for s, e in ivs)

    def iv_overlaps(a, b, ivs):
        """True if any (start,end) interval overlaps [a,b]."""
        return any(min(b, e) - max(a, s) > 0 for s, e in ivs)

    gaps = []
    for i, (a, b, pid, nid) in enumerate(raw):
        dur = b - a
        sil = iv_seconds(a, b, vad_silence)            # 0.0 when VAD is unavailable
        has_speech = iv_overlaps(a, b, vad_speech)     # False when VAD is unavailable
        frac = sil / dur if dur > 0 else 0.0
        gaps.append({
            "id": f"{file_id}/gap{i:04d}", "start": round(a, 3), "end": round(b, 3),
            "duration": round(dur, 3), "prev_segment": pid, "next_segment": nid,
            "silence_fraction": round(frac, 2),
            "has_speech_event": has_speech,
            # default editorial reading: a mostly-silent gap with no speech is removable dead air
            "removable_default": frac >= 0.6 and not has_speech,
            "explanation": f"gap {mmss(a)}-{mmss(b)} ({dur:.1f}s, {frac:.0%} silence)",
        })

    out = os.path.join(root, "out/signals/gap_candidates.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)   # signals/ is no longer created upstream
    json.dump({"file_id": file_id, "gaps": gaps}, open(out, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    rm = sum(1 for g in gaps if g["removable_default"])
    print(f"gaps: {len(gaps)} ({rm} removable-by-default silence/wait) -> {os.path.relpath(out, root)}")


if __name__ == "__main__":
    main()
