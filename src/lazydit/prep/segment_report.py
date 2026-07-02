#!/usr/bin/env python3
"""segment_report.py — the human-readable segmentation report (summary, boundary examples, full table).

Pure formatter over the beats/segments the core produced; not consumed by any later stage."""
from __future__ import annotations

import os
import statistics

from lazydit.prep.segmentation import HUGE_SEG, TINY_SEG, excerpt


def mmss(t):
    """Format seconds as m:ss (clamped at 0) for human-readable timestamps."""
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def write_report(out_dir, tr, beats, segments):
    """Write the human-readable segmentation report (summary, boundary examples, full table)."""
    bd = [b["duration"] for b in beats]
    sd = [s["duration"] for s in segments]
    w2c = {w["id"]: w["chunk_id"] for w in tr["words"]}
    multichunk = sum(1 for b in beats if len({w2c.get(wid) for wid in b["word_ids"]}) > 1)
    tiny = [s for s in segments if s["duration"] < TINY_SEG]
    huge = [s for s in segments if s["duration"] > HUGE_SEG]
    longest = sorted(segments, key=lambda s: -s["duration"])[:5]
    shortest = sorted(segments, key=lambda s: s["duration"])[:5]

    L = ["# Segmentation Report", "",
         f"> Built from `out/asr/transcript.json` ({tr['file_id']}, window "
         f"{mmss(tr['window_start'])}-{mmss(tr['window_end'])}). Deterministic; no LLM, "
         "no keep/remove decisions. Beats are pause/sentence-bounded; segments group beats into "
         "idea-units via pauses + a configurable per-language discourse-marker lexicon + long-silence "
         "boundaries.", ""]

    # A. Summary
    L += ["## A. Summary", "", "| metric | value |", "| --- | --- |",
          f"| words | {len(tr['words'])} |",
          f"| ASR chunks (Whisper) | {len(tr['chunks'])} |",
          f"| beats | {len(beats)} |",
          f"| segments | {len(segments)} |",
          f"| beats spanning ≥2 Whisper chunks (≠ chunk list) | {multichunk} of {len(beats)} |",
          f"| beat duration mean / median | {(statistics.mean(bd) if bd else 0.0):.2f}s / {(statistics.median(bd) if bd else 0.0):.2f}s |",
          f"| segment duration mean / median | {(statistics.mean(sd) if sd else 0.0):.2f}s / {(statistics.median(sd) if sd else 0.0):.2f}s |",
          f"| suspicious tiny segments (<{TINY_SEG}s) | {len(tiny)} |",
          f"| suspicious huge segments (>{HUGE_SEG}s) | {len(huge)} |", ""]
    L += ["**Longest segments:**"]
    L += [f"- `{s['id']}` {mmss(s['start'])}-{mmss(s['end'])} ({s['duration']:.0f}s, {s['n_beats']} beats): "
          f"{excerpt(s['text'], 90, 40)}" for s in longest]
    L += ["", "**Shortest segments:**"]
    L += [f"- `{s['id']}` {mmss(s['start'])}-{mmss(s['end'])} ({s['duration']:.2f}s): {s['text'][:70]}"
          for s in shortest]
    L += [""]

    # B. Boundary examples — auto-selected from the data (no hardcoded timestamps).
    L += ["## B. Boundary examples (auto-selected)", "",
          "> Segments at the strongest detected boundaries (largest preceding pause) plus any segment "
          "the detector flagged for review — chosen from the data, not from hardcoded landmark times.", ""]
    gapped = sorted(({"seg": segments[i], "gap": segments[i]["start"] - segments[i - 1]["end"]}
                     for i in range(1, len(segments))), key=lambda x: -x["gap"])[:6]
    L += ["### Strongest segment boundaries (largest preceding pause)", ""]
    for g in gapped:
        s = g["seg"]
        warn = ("  ⚠️ " + "; ".join(s["warnings"])) if s["warnings"] else ""
        L += [f"- `{s['id'].split('/')[-1]}` **{mmss(s['start'])}-{mmss(s['end'])}** "
              f"(gap {g['gap']:.2f}s, {s['duration']:.1f}s, {s['n_beats']} beats) — "
              f"start: _{s['boundary_reasons'][0]}_{warn}",
              f"  > {excerpt(s['text'], 200, 80)}"]
    L += [""]

    flagged = [s for s in segments if s["warnings"]]
    L += ["### Flagged segments (review)", ""]
    if not flagged:
        L += ["_(none — no tiny/huge/low-confidence/mid-thought segments)_", ""]
    else:
        for s in flagged[:10]:
            L += [f"- `{s['id'].split('/')[-1]}` {mmss(s['start'])}-{mmss(s['end'])} "
                  f"({s['duration']:.1f}s) — ⚠️ {'; '.join(s['warnings'])}",
                  f"  > {excerpt(s['text'], 160, 60)}"]
        L += [""]

    # C. Inspectability (all segments)
    L += ["## C. Segment inspectability (all segments)", "",
          "| id | start-end | dur | beats | words | start reason | signals | warnings |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in segments:
        L += [f"| `{s['id'].split('/')[-1]}` | {mmss(s['start'])}-{mmss(s['end'])} | "
              f"{s['duration']:.1f}s | {s['n_beats']} | {s['n_words']} | "
              f"{s['boundary_reasons'][0]} | {','.join(s['signals_used'])} | "
              f"{'; '.join(s['warnings']) or '-'} |"]
    L += [""]
    L += ["---", "_No keep/remove decisions here. Success = these are usable editorial units (not raw "
          "Whisper chunks), long takes aren't shredded, and transitions are inspectable — enough "
          "granularity for the later relation/decision layer._"]

    open(os.path.join(out_dir, "segmentation_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
