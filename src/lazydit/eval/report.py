#!/usr/bin/env python3
"""report.py — render the editorial-decision scorer's Markdown report.

Failures first and loud, then metrics, the per-case table, ambiguity detail, the decision diff, and
warnings — so editorial mistakes are obvious. Pure formatter over the EvaluationResult that scoring
produced."""
from __future__ import annotations

import os

from lazydit.eval import schemas as E
from lazydit.eval.scoring import mmss

FAIL_LABEL = {
    "FALSE_REMOVAL": "FALSE REMOVAL (cut content that should stay)",
    "MISSED_REMOVAL": "MISSED REMOVAL (kept junk that should go)",
    "AMBIGUOUS_FORCED": "AMBIGUOUS REGION FORCE-CUT (no flag / payoff lost)",
}


def write_report(res: E.EvaluationResult, segments, decisions, paths, out_md: str):
    """Render the Markdown report — failures first and loud, then metrics, per-case table,
    ambiguity detail, decision diff, and warnings — so editorial mistakes are obvious."""
    L: list[str] = []
    banner = "✅ PASS" if res.verdict == "PASS" else "❌ FAIL"
    L += [f"# Editorial Decision Report — {banner}", ""]
    L += [f"> **{res.summary}**", ""]
    L += [f"Inputs: `{paths['annotation']}` vs `{paths['segments']}` + `{paths['decisions']}`.", ""]

    # FAILURES first — loud and actionable
    fails = [c for c in res.cases if not c.passed]
    L += ["## ❌ Failures (fix these)", ""]
    if not fails and res.required_beats_preserved == res.required_beats_total \
            and res.junk_removed == res.junk_total and not res.over_removal_flag \
            and not res.under_removal_flag:
        L += ["_None — every check passed._", ""]
    else:
        for c in fails:
            seglist = ", ".join(c.overlapping_segment_ids) or "(no segments)"
            L += [f"- ❌ **{FAIL_LABEL.get(c.failure, c.failure)}** "
                  f"@ `{mmss(c.region.start)}–{mmss(c.region.end)}` — *{c.region.label}*  "]
            L += [f"  expected **{c.expectation}**, but {c.detail}  "]
            L += [f"  segments: {seglist}"]
            # show the offending decisions' own words
            for sid in c.overlapping_segment_ids:
                d = decisions.get(sid)
                if d and ((c.expectation == "keep" and d.is_removal())
                          or (c.expectation == "remove" and d.survives())
                          or (c.expectation == "ambiguous" and d.is_removal() and d.safe_to_auto_remove)):
                    L += [f"    - `{sid}` → **{d.action}** (conf {d.confidence}, {d.category}): {d.reason}"]
            L += [""]
        lost = [b for b in res.beats if not b.preserved]
        if lost:
            L += ["**Required semantic beats LOST:**"]
            L += [f"- ❌ `{mmss(b.region.start)}–{mmss(b.region.end)}` *{b.region.label}* "
                  f"({b.removed_fraction:.0%} removed)" for b in lost]
            L += [""]
        kept_junk = [j for j in res.junk if not j.removed]
        if kept_junk:
            L += ["**Forbidden junk KEPT:**"]
            L += [f"- ❌ `{mmss(j.region.start)}–{mmss(j.region.end)}` *{j.region.label}* "
                  f"(only {j.removed_fraction:.0%} removed)" for j in kept_junk]
            L += [""]
        if res.over_removal_flag:
            L += [f"- ⚠️ **Over-removal:** {res.over_removal_seconds}s removed inside keep-regions.", ""]
        if res.under_removal_flag:
            L += [f"- ⚠️ **Under-removal:** {res.under_removal_seconds}s of junk survived.", ""]

    # metrics
    L += ["## Metrics", ""]
    L += ["| metric | value |", "| --- | --- |"]
    L += [f"| cases passed | {res.n_pass}/{res.n_cases} |"]
    L += [f"| false removals | {res.false_removals} |"]
    L += [f"| missed removals | {res.missed_removals} |"]
    L += [f"| ambiguous handled | {res.ambiguous_handled}/{res.ambiguous_total} |"]
    L += [f"| required beats preserved | {res.required_beats_preserved}/{res.required_beats_total} |"]
    L += [f"| forbidden junk removed | {res.junk_removed}/{res.junk_total} |"]
    L += [f"| over-removal flag | {res.over_removal_flag} ({res.over_removal_seconds}s) |"]
    L += [f"| under-removal flag | {res.under_removal_flag} ({res.under_removal_seconds}s) |", ""]

    # per-case table
    L += ["## All cases", "", "| region | expected | result | removed | flagged | note |",
          "| --- | --- | --- | --- | --- | --- |"]
    for c in res.cases:
        mark = "✅" if c.passed else "❌"
        L += [f"| {mmss(c.region.start)}–{mmss(c.region.end)} | {c.expectation} | "
              f"{mark} {c.disposition} | {c.removed_fraction:.0%} | {c.flagged_fraction:.0%} | {c.detail} |"]
    L += [""]

    # ambiguity detail
    amb = [c for c in res.cases if c.expectation == "ambiguous"]
    if amb:
        L += ["## Ambiguous regions", "",
              "_Pass = the system either flagged the region (`needs_human_review` / "
              "`needs_wider_context`) or matched one acceptable edit, **and** kept every required beat._", ""]
        for c in amb:
            mark = "✅ handled" if c.passed else "❌ forced"
            L += [f"- {mark} @ `{mmss(c.region.start)}–{mmss(c.region.end)}`: {c.detail}"]
        L += [""]

    # decision diff
    L += ["## Decision diff vs previous run", ""]
    dd = res.decision_diff
    if dd.get("first_run"):
        L += ["_First run — no previous decisions to diff against._", ""]
    else:
        if not dd["changed"] and not dd["added"] and not dd["removed"]:
            L += ["_No change since the previous run._", ""]
        else:
            for sid, (a, b) in dd["changed"].items():
                L += [f"- `{sid}`: **{a} → {b}**"]
            for sid in dd["added"]:
                L += [f"- `{sid}`: added"]
            for sid in dd["removed"]:
                L += [f"- `{sid}`: removed"]
            L += [""]

    if res.warnings:
        L += ["## Warnings", ""] + [f"- ⚠️ {w}" for w in res.warnings] + [""]

    L += ["---",
          "_The scorer compares a decision pass against the annotation; a clean run means the "
          "produced cut matches the intended edit within tolerance._"]

    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    open(out_md, "w", encoding="utf-8").write("\n".join(L) + "\n")
