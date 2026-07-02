#!/usr/bin/env python3
"""render.py — assemble the final cut.

`fold_intervals` folds the studio's review decisions (manual edits + cut flags) into the final kept
timeline; `render` extracts each kept interval frame-accurately and stream-concats them into final.mp4.
This is the only step that drives ffmpeg ENCODING directly (rather than spawning a stage module), which
is why it lives apart from the stage chain in pipeline.py.
"""
from __future__ import annotations

import json
import os
import subprocess

from lazydit.core import timeline as TL  # (merge/subtract for the fold)
from lazydit.proc import _emit_print, _run


def fold_intervals(sections_doc, decisions):
    """Fold studio decisions into final kept intervals.

    The exported baseline may be either AUTO (review material is still present) or PROPOSED (AI cuts are
    already applied). A flag marked keep must therefore re-add its source range before manual cuts are
    applied; otherwise a reviewer can click Keep on a proposed AI cut and still render it removed.
    Manual edits then layer on top, and explicit cut flags remove their ranges last."""
    kept = TL.merge([[i["start"], i["end"]] for i in sections_doc.get("kept_intervals", [])])
    flags = (decisions or {}).get("flags", {}) or {}
    sections = sections_doc.get("sections", [])
    # Drop STALE studio flags: re-running decide re-numbers positional rr-ids, so a saved flag whose
    # recorded source_start no longer matches the section it now keys would apply Keep/Cut to the WRONG
    # content. Drop any flag whose source_start moved > 0.05s; a flag with no recorded source_start
    # predates this guard and is trusted. (The studio mirrors this rule client-side.)
    cur_start = {sec["id"]: sec.get("source_start") for sec in sections}
    fresh, stale = {}, 0
    for fid, f in flags.items():
        fs, cs = (f or {}).get("source_start"), cur_start.get(fid)
        if fs is not None and cs is not None and abs(float(fs) - float(cs)) > 0.05:
            stale += 1
            continue
        fresh[fid] = f
    if stale:
        print(f"  fold: dropped {stale} stale studio flag(s) (source_start moved > 0.05s since decide re-ran)")
    flags = fresh
    for sec in sections:
        if flags.get(sec["id"], {}).get("decision") == "keep":
            kept = TL.merge(kept + [[sec["source_start"], sec["source_end"]]])
    edits = (decisions or {}).get("edits", {}) or {}
    for r in edits.get("restore", []) or []:
        kept = TL.merge(kept + [[r["start"], r["end"]]])
    for c in edits.get("cut", []) or []:
        kept = TL.subtract(kept, c["start"], c["end"])
    for sec in sections:
        if flags.get(sec["id"], {}).get("decision") == "cut":
            kept = TL.subtract(kept, sec["source_start"], sec["source_end"])
    return [{"start": round(s, 3), "end": round(e, 3)} for s, e in TL.merge(kept)]


def render(root, cfg=None, emit=_emit_print):
    """Render the final cut: per-segment extract (frame-accurate) + concat demuxer -> final.mp4.
    A single 300+-branch filter_complex hangs, so we extract each kept interval then stream-concat."""
    out_dir = os.path.join(root, "out", "export")
    sections = json.load(open(os.path.join(out_dir, "sections.json"), encoding="utf-8"))
    dec_path = os.path.join(out_dir, "decisions.json")
    decisions = json.load(open(dec_path, encoding="utf-8")) if os.path.exists(dec_path) else {}
    intervals = fold_intervals(sections, decisions)
    if not intervals:
        raise RuntimeError("no intervals left after folding decisions — nothing to render")
    src = sections["source"]
    num, den = sections.get("fps", [30, 1])
    num, den = int(num), int(den or 1)
    fps_arg = f"{num}/{den}"                    # exact rational (e.g. 30000/1001) — never round()-collapse 29.97->30
    ts = num if num > 1000 else num * 1000      # high-res timebase matching the real fps (not a hardcoded 30000)

    def _snap(t):
        """Quantize a source time to a whole frame on the real fps grid — the SAME grid export uses, so
        the rendered final.mp4 cuts on identical frame boundaries to the FCPXML/EDL handed to Resolve."""
        return round(t * num / den) * den / num

    seg_dir = os.path.join(out_dir, "_segs")
    os.makedirs(seg_dir, exist_ok=True)
    for f in os.listdir(seg_dir):
        if f.startswith("clip_") and f.endswith(".mp4"):
            os.remove(os.path.join(seg_dir, f))

    n = len(intervals)
    listing = []
    emit(f"=== render: {n} segments, kept {sum(i['end']-i['start'] for i in intervals):.1f}s ===")
    for i, iv in enumerate(intervals):
        clip = os.path.join(seg_dir, f"clip_{i:04d}.mp4")
        s0, e0 = _snap(iv["start"]), _snap(iv["end"])    # cut on whole frames -> render == FCPXML/EDL edit
        dur = e0 - s0
        if dur <= 0:
            continue
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{s0:.6f}", "-t", f"{dur:.6f}", "-i", src,
               "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-r", fps_arg,
               "-c:a", "aac", "-ar", "48000", "-ac", "2", "-video_track_timescale", str(ts), clip]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            raise RuntimeError(
                f"ffmpeg failed extracting clip {i} ({s0:.3f}-{e0:.3f}s) from {src} "
                f"(exit {e.returncode}):\n{err[-2000:]}") from e
        listing.append(f"file '_segs/{os.path.basename(clip)}'")
        if (i + 1) % 10 == 0 or i + 1 == n:
            emit(f"  segment {i+1}/{n}")

    concat_txt = os.path.join(out_dir, "_final_concat.txt")
    open(concat_txt, "w", encoding="utf-8").write("\n".join(listing) + "\n")
    final = os.path.join(out_dir, "final.mp4")
    emit("  concatenating…")
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
          "-i", concat_txt, "-c", "copy", "-movflags", "+faststart", final], emit)
    emit(f"=== render done -> {os.path.relpath(final, root)} ===")
    return final
