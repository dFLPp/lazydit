#!/usr/bin/env python3
"""
evaluate.py — the LEGACY per-segment editorial-decision scorer (stage ENTRY POINT).

This grades the old whole-segment decisions.json (EditorialDecision) format. The LIVE pipeline emits
an EditorialPlan + derived timeline, scored by `lazydit.eval.plan` (keep-intervals + review_regions) —
prefer that for current runs. This scorer is kept for re-scoring legacy decision sets.

Compares a decision set (decisions.json over segments.json) against a ground-truth annotation file
you supply and emits a Markdown report that makes editorial FAILURES obvious, plus a machine-readable
result.json.

  * The annotation is the ground truth and is used ONLY by this scorer — never an input to
    segmentation or decision-making.
  * The scorer maps annotation regions -> overlapping segments by time, with a boundary tolerance,
    so segments need not align to the annotation boundaries.

The loaders + scorer live in `scoring`; the Markdown rendering in `report`. This module parses args,
runs the scorer, and writes the outputs.

Run (inside the venv):  python -m lazydit.eval.evaluate
      python -m lazydit.eval.evaluate --annotation annotation.json \
          --segments segments.json --decisions decisions.json --out out
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from lazydit.eval.report import write_report
from lazydit.eval.scoring import decision_diff, evaluate, load_decisions, load_segments


def main():
    """CLI entry: score the inputs, write report + result.json, snapshot decisions, exit 0/2."""
    ap = argparse.ArgumentParser(description="Score editorial decisions against a ground-truth annotation.")
    # Defaults are relative to the current dir — supply your own annotation + segments/decisions (see README).
    ap.add_argument("--annotation", default="annotations/annotated_example.json",
                    help="ground-truth annotation JSON")
    ap.add_argument("--segments", default="sample/segments.json")
    ap.add_argument("--decisions", default="sample/decisions.json")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    segments = load_segments(args.segments)
    decisions = load_decisions(args.decisions)
    res = evaluate(args.annotation, args.segments, args.decisions)

    os.makedirs(args.out, exist_ok=True)
    prev_path = os.path.join(args.out, ".decisions_prev.json")
    res.decision_diff = decision_diff(decisions, prev_path)

    paths = {"annotation": os.path.relpath(args.annotation),
             "segments": os.path.relpath(args.segments),
             "decisions": os.path.relpath(args.decisions)}
    report_md = os.path.join(args.out, "evaluation_report.md")
    write_report(res, segments, decisions, paths, report_md)
    json.dump(asdict(res), open(os.path.join(args.out, "evaluation_result.json"), "w",
                                encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump({sid: d.action for sid, d in decisions.items()},
              open(prev_path, "w", encoding="utf-8"), indent=2)

    print(f"verdict: {res.verdict}")
    print(res.summary)
    print(f"report: {os.path.relpath(report_md)}")
    # exit non-zero on FAIL so the harness is CI-usable later; a non-PASS verdict is the scorer
    # correctly flagging a mismatch with the annotation.
    sys.exit(0 if res.verdict == "PASS" else 2)


if __name__ == "__main__":
    main()
