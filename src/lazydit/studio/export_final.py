#!/usr/bin/env python3
"""export_final.py — re-emit the final interchange (FCPXML / EDL / cutlist) from the folded studio
decisions. Pure business logic (no HTTP): the server calls this synchronously for /api/export-final, so
the CLI and the UI produce byte-identical final files."""
from __future__ import annotations

import json
import os

from lazydit import pipeline as P
from lazydit.export import fcpxml as EX


def export_final(out_dir: str) -> dict:
    """Fold sections.json + decisions.json in `out_dir` into kept intervals and write
    final.{fcpxml,edl,cutlist.json} there. Returns a small summary dict, or {'error': ...} when nothing
    is left to emit."""
    sections_path = os.path.join(out_dir, "sections.json")
    decisions_path = os.path.join(out_dir, "decisions.json")
    if not os.path.exists(sections_path):     # nothing to fold yet -> a clean error, not a 500
        return {"error": "no sections.json — run export first"}
    sd = json.load(open(sections_path, encoding="utf-8"))
    dec = json.load(open(decisions_path, encoding="utf-8")) if os.path.exists(decisions_path) else {}
    intervals = P.fold_intervals(sd, dec)
    if not intervals:
        return {"error": "no intervals left after folding decisions"}
    src, (num, den) = sd["source"], sd.get("fps", [30, 1])
    flags = dec.get("flags", {})
    open_secs = [s for s in sd.get("sections", [])
                 if flags.get(s["id"], {}).get("decision") in (None, "pending", "unsure")]
    asset = EX.ffprobe_duration(src) or sd.get("source_duration_s")
    EX.write_fcpxml(os.path.join(out_dir, "final.fcpxml"), src, intervals, open_secs, num, den, asset)
    EX.write_edl(os.path.join(out_dir, "final.edl"), src, intervals, num, den)
    json.dump({"source": src, "fps": [num, den], "n_clips": len(intervals),
               "kept_s": round(sum(i["end"] - i["start"] for i in intervals), 3),
               "kept_intervals": intervals},
              open(os.path.join(out_dir, "final.cutlist.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    cut = sum(1 for f in flags.values() if f.get("decision") == "cut")
    return {"ok": True, "n_clips": len(intervals),
            "kept_s": round(sum(i["end"] - i["start"] for i in intervals), 1),
            "cut_flags": cut, "files": ["final.fcpxml", "final.edl", "final.cutlist.json"]}
