#!/usr/bin/env python3
"""compare.py — offline scorer: measure a produced keep-timeline against a reference human edit.

Reads a produced timeline (an editorial_plan.json — its {auto,proposed}_keep_intervals per --which — or a
derived_keep_intervals.json) and a human reference (a bare JSON list of {"start","end"} or an object with
a `keep_intervals` key), then reports keep precision/recall/F1, removed-time precision/recall, and
boundary F1 at 0.5 s and 2.0 s tolerance, plus total kept/removed seconds for both sides. All numbers come
from the shared metric primitives in `lazydit.eval` (interval_metrics / boundary_metrics) — no math is
reimplemented here. Pure offline analysis: reads two files, prints numbers, touches nothing else."""
from __future__ import annotations

import argparse
import json
import sys

from lazydit.eval import metrics as M
from lazydit.eval.interval_metrics import _merge, _total_len


# ----------------------------- loading -------------------------------------------------

def _to_intervals(iv):
    """Coerce a list of {start,end} objects into [start, end] float pairs."""
    return [[float(x["start"]), float(x["end"])] for x in (iv or [])]


def load_plan_keep(path: str, which: str):
    """Keep-intervals from a produced timeline file. Prefers the requested {which}_keep_intervals, then
    the other timeline, then a legacy single derived_keep_intervals / keep_intervals list."""
    doc = json.load(open(path, encoding="utf-8"))
    key = "auto_keep_intervals" if which == "auto" else "proposed_keep_intervals"
    for k in (key, "auto_keep_intervals", "proposed_keep_intervals",
              "derived_keep_intervals", "keep_intervals"):
        if isinstance(doc.get(k), list):
            return _to_intervals(doc[k])
    raise SystemExit(f"no keep intervals in {path} (looked for {key})")


def load_human_keep(path: str):
    """Keep-intervals from a reference edit: a bare JSON list of {start,end}, or an object with a
    `keep_intervals` key."""
    doc = json.load(open(path, encoding="utf-8"))
    if isinstance(doc, dict):
        if not isinstance(doc.get("keep_intervals"), list):
            raise SystemExit(f"reference object has no 'keep_intervals' list: {path}")
        return _to_intervals(doc["keep_intervals"])
    return _to_intervals(doc)


# ----------------------------- scoring -------------------------------------------------

def _complement(intervals, total_end):
    """The removed timeline = [0, total_end] minus the kept intervals (merged)."""
    removed, cur = [], 0.0
    for a, b in _merge(intervals):
        if a > cur:
            removed.append([cur, a])
        cur = max(cur, b)
    if cur < total_end:
        removed.append([cur, total_end])
    return removed


def _boundaries(intervals):
    """Cut points of a keep-set: the start + end of every merged interval."""
    return [pt for a, b in _merge(intervals) for pt in (a, b)]


def compare_intervals(ref_keep, hyp_keep) -> dict:
    """Score a produced keep-timeline (hyp) against a reference edit (ref). Pure: two lists of
    [start, end] second intervals in, a metrics dict out (keep P/R/F1, removed P/R, boundary F1 at
    0.5 s + 2.0 s, and total kept/removed seconds per side)."""
    total_end = max([e for _, e in _merge(hyp_keep)] + [e for _, e in _merge(ref_keep)] + [0.0])
    ref_removed, hyp_removed = _complement(ref_keep, total_end), _complement(hyp_keep, total_end)
    keep = M.keep_prf(ref_keep, hyp_keep)
    removed = M.remove_prf(ref_removed, hyp_removed)
    b05 = M.boundary_prf(_boundaries(ref_keep), _boundaries(hyp_keep), 0.5)
    b20 = M.boundary_prf(_boundaries(ref_keep), _boundaries(hyp_keep), 2.0)
    return {
        "keep": keep, "removed": removed, "boundary_0.5s": b05, "boundary_2.0s": b20,
        "ref_kept_s": _total_len(ref_keep), "hyp_kept_s": _total_len(hyp_keep),
        "ref_removed_s": _total_len(ref_removed), "hyp_removed_s": _total_len(hyp_removed),
        "span_end_s": total_end,
    }


def _fmt(r: dict) -> str:
    """Human-readable one-screen report."""
    k, rm, b5, b2 = r["keep"], r["removed"], r["boundary_0.5s"], r["boundary_2.0s"]
    return "\n".join([
        "keep      P={:.3f}  R={:.3f}  F1={:.3f}".format(k["precision"], k["recall"], k["f1"]),
        "removed   P={:.3f}  R={:.3f}".format(rm["precision"], rm["recall"]),
        "boundary  F1@0.5s={:.3f}  F1@2.0s={:.3f}".format(b5["f1"], b2["f1"]),
        "kept_s    ref={:.1f}  produced={:.1f}".format(r["ref_kept_s"], r["hyp_kept_s"]),
        "removed_s ref={:.1f}  produced={:.1f}".format(r["ref_removed_s"], r["hyp_removed_s"]),
        "span_s    {:.1f}".format(r["span_end_s"]),
    ])


def main(argv=None) -> int:
    """CLI entry: load both timelines, score, print the report + a JSON summary. Returns an exit code."""
    ap = argparse.ArgumentParser(
        description="Score a produced keep-timeline against a reference human edit.")
    ap.add_argument("--plan", required=True,
                    help="produced timeline: editorial_plan.json or derived_keep_intervals.json")
    ap.add_argument("--human", required=True,
                    help="reference edit: a JSON list of {start,end}, or an object with keep_intervals")
    ap.add_argument("--which", choices=["proposed", "auto"], default="proposed",
                    help="which produced timeline to score when the plan carries both (default proposed)")
    args = ap.parse_args(argv)

    hyp_keep = load_plan_keep(args.plan, args.which)
    ref_keep = load_human_keep(args.human)
    r = compare_intervals(ref_keep, hyp_keep)
    print(f"[compare] produced={args.plan} ({args.which})  reference={args.human}")
    print(_fmt(r))
    print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
