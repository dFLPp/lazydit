#!/usr/bin/env python3
"""scoring.py — load the inputs and score editorial decisions against a ground-truth annotation.

Loaders (segments / decisions / annotation), the region-overlap math, and the `evaluate` scorer that
folds per-case keep/remove/ambiguous checks + global beat/junk + over/under-removal into a PASS/FAIL
result. The annotation is the ground truth and is used ONLY here — never an input to segmentation or
decisions. The Markdown rendering lives in `report`."""
from __future__ import annotations

import json
import os

from lazydit.core import schemas as S  # production types: ACTIONS, EditorialDecision, Segment
from lazydit.eval import schemas as E  # annotation + score-report types
# shared per-region grading thresholds live in eval.schemas so both scorers use identical numbers
from lazydit.eval.schemas import (BEAT_MAX_REMOVED, JUNK_MIN_REMOVED, KEEP_MAX_REMOVED,
                               REMOVE_MIN_REMOVED)

# --- thresholds unique to this segment-label scorer (the shared four are imported above) ---
OVER_REMOVAL_SECONDS = 5.0  # total removed time inside keep-regions above this -> flag
UNDER_REMOVAL_SECONDS = 5.0 # total surviving time inside remove-regions above this -> flag


def mmss(t: float) -> str:
    """Seconds -> human "M:SS" stamp for report regions (clamped non-negative)."""
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Length of the time overlap between intervals [a0,a1] and [b0,b1] (0 if disjoint)."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def load_segments(path: str) -> dict[str, S.Segment]:
    """Load segments.json (dict-wrapped or bare list) into id -> Segment."""
    raw = json.load(open(path, encoding="utf-8"))
    items = raw["segments"] if isinstance(raw, dict) else raw
    return {d["id"]: S.Segment.from_dict(d) for d in items}


def load_decisions(path: str) -> dict[str, S.EditorialDecision]:
    """Load decisions.json (dict-wrapped or bare list) into segment_id -> EditorialDecision."""
    raw = json.load(open(path, encoding="utf-8"))
    items = raw["decisions"] if isinstance(raw, dict) else raw
    return {d["segment_id"]: S.EditorialDecision.from_dict(d) for d in items}


def load_annotation(path: str):
    """Load the ground-truth annotation into (raw, cases, required-beats, forbidden-junk).

    The default boundary tolerance is read once and threaded into each case."""
    raw = json.load(open(path, encoding="utf-8"))
    tol = float(raw.get("default_boundary_tolerance_s", 1.5))
    cases = [E.EvaluationCase.from_dict(c, default_tol=tol) for c in raw.get("cases", [])]
    req = [E.Region.from_dict(r) for r in raw.get("required_semantic_beats", [])]
    junk = [E.Region.from_dict(r) for r in raw.get("forbidden_junk", [])]
    return raw, cases, req, junk


def disposition(dec: S.EditorialDecision | None) -> str:
    """Collapse a decision to one bucket: removed / flagged / surviving / undecided."""
    if dec is None:
        return "undecided"
    if dec.is_removal():
        return "removed"
    if dec.is_flag():
        return "flagged"
    if dec.survives():
        return "surviving"
    return "undecided"


def region_fractions(region: E.Region, segments, decisions, tol: float):
    """Time-weighted fractions of `region` that are removed / surviving / flagged.

    The region is shrunk by `tol` on each side (when long enough) so segments that
    slightly overshoot the note boundary are not penalised."""
    dur = region.duration
    if dur > 2 * tol:
        a0, a1 = region.start + tol, region.end - tol
    else:
        a0, a1 = region.start, region.end
    eff = max(1e-9, a1 - a0)

    buckets = {"removed": 0.0, "surviving": 0.0, "flagged": 0.0, "undecided": 0.0}
    seg_ids: list[str] = []
    for seg in segments.values():
        ov = overlap(a0, a1, seg.start, seg.end)
        if ov > 0:
            buckets[disposition(decisions.get(seg.id))] += ov
            seg_ids.append(seg.id)
    fr = {k: v / eff for k, v in buckets.items()}
    coverage = sum(buckets.values()) / eff
    return fr, coverage, seg_ids


def removed_seconds(region: E.Region, segments, decisions) -> float:
    """Actual removed seconds inside a region (no tolerance — for global tallies)."""
    total = 0.0
    for seg in segments.values():
        if disposition(decisions.get(seg.id)) == "removed":
            total += overlap(region.start, region.end, seg.start, seg.end)
    return total


def surviving_seconds(region: E.Region, segments, decisions) -> float:
    total = 0.0
    for seg in segments.values():
        if disposition(decisions.get(seg.id)) == "surviving":
            total += overlap(region.start, region.end, seg.start, seg.end)
    return total


def outcome_matches(outcome: E.AcceptableOutcome, segments, decisions, tol: float) -> bool:
    """An acceptable edit matches if its `remove` sub-regions are mostly removed and
    its `keep` sub-regions are mostly kept."""
    for r in outcome.remove:
        fr, _, _ = region_fractions(r, segments, decisions, tol)
        if fr["removed"] < REMOVE_MIN_REMOVED:
            return False
    for k in outcome.keep:
        fr, _, _ = region_fractions(k, segments, decisions, tol)
        if fr["removed"] > KEEP_MAX_REMOVED:
            return False
    return True


def evaluate(annotation_path, segments_path, decisions_path) -> E.EvaluationResult:
    """Score decisions against the annotation: per-case pass/fail, beats, junk, over/under-removal.

    Walks each annotation case (keep / remove / ambiguous), tallies global semantic-beat and
    forbidden-junk checks, and folds it all into a PASS/FAIL EvaluationResult with warnings."""
    _, cases, req_beats, junk = load_annotation(annotation_path)
    segments = load_segments(segments_path)
    decisions = load_decisions(decisions_path)

    warnings: list[str] = []
    # validation: unknown actions / categories, segments without decisions
    for sid, dec in decisions.items():
        if dec.action not in S.ACTIONS:
            warnings.append(f"decision for {sid} has unknown action '{dec.action}'")
        if sid not in segments:
            warnings.append(f"decision references unknown segment '{sid}'")
    undecided = [sid for sid in segments if sid not in decisions]
    if undecided:
        warnings.append(f"{len(undecided)} segment(s) have no decision: {', '.join(undecided)}")

    case_results: list[E.CaseResult] = []
    false_removals = missed_removals = 0
    ambiguous_total = ambiguous_handled = 0
    over_seconds = under_seconds = 0.0

    for c in cases:
        tol = c.boundary_tolerance_s
        fr, cov, seg_ids = region_fractions(c.region, segments, decisions, tol)
        rem, surv, flag = fr["removed"], fr["surviving"], fr["flagged"]

        passed = True
        failure = None
        detail = ""

        if c.expectation == "keep":
            if rem > KEEP_MAX_REMOVED:
                passed, failure = False, "FALSE_REMOVAL"
                false_removals += 1
                detail = f"{rem:.0%} of a keep region was removed (limit {KEEP_MAX_REMOVED:.0%})."
            else:
                detail = f"kept ({surv:.0%} survives, {rem:.0%} removed)."
            disp = "kept" if passed else "over-removed"
            over_seconds += removed_seconds(c.region, segments, decisions)

        elif c.expectation == "remove":
            if rem < REMOVE_MIN_REMOVED:
                passed, failure = False, "MISSED_REMOVAL"
                missed_removals += 1
                detail = f"only {rem:.0%} of a remove region was removed (need {REMOVE_MIN_REMOVED:.0%})."
            else:
                detail = f"removed ({rem:.0%})."
            disp = "removed" if passed else "kept-junk"
            under_seconds += surviving_seconds(c.region, segments, decisions)

        elif c.expectation == "ambiguous":
            ambiguous_total += 1
            deferred = flag > 0.0
            matched = any(outcome_matches(o, segments, decisions, tol)
                          for o in c.acceptable_outcomes)
            # required beats inside the ambiguous region must survive regardless
            beat_lost = False
            for b in c.required_semantic_beats:
                bfr, _, _ = region_fractions(b, segments, decisions, tol)
                if bfr["removed"] > BEAT_MAX_REMOVED:
                    beat_lost = True
            if (deferred or matched) and not beat_lost:
                passed = True
                ambiguous_handled += 1
                how = "flagged for review" if deferred else "matched an acceptable edit"
                detail = f"handled ({how})."
                disp = "flagged" if deferred else "matched"
            else:
                passed, failure = False, "AMBIGUOUS_FORCED"
                why = []
                if not deferred and not matched:
                    why.append("force-cut without flagging and matched no acceptable edit")
                if beat_lost:
                    why.append("removed a required semantic beat (the fix/payoff)")
                detail = "; ".join(why) + "."
                disp = "forced"
        else:
            warnings.append(f"case has unknown expectation '{c.expectation}'")
            continue

        case_results.append(E.CaseResult(
            region=c.region, expectation=c.expectation, passed=passed, disposition=disp,
            removed_fraction=round(rem, 4), surviving_fraction=round(surv, 4),
            flagged_fraction=round(flag, 4), coverage=round(cov, 4),
            overlapping_segment_ids=seg_ids, failure=failure, detail=detail,
        ))
        if cov < 0.9:
            warnings.append(
                f"region {mmss(c.region.start)}-{mmss(c.region.end)} only {cov:.0%} covered by segments")

    # required semantic beats (global)
    beat_checks: list[E.BeatCheck] = []
    for b in req_beats:
        fr, _, _ = region_fractions(b, segments, decisions, 1.5)
        beat_checks.append(E.BeatCheck(region=b, preserved=fr["removed"] <= BEAT_MAX_REMOVED,
                                       removed_fraction=round(fr["removed"], 4)))
    beats_preserved = sum(1 for x in beat_checks if x.preserved)

    # forbidden junk (global)
    junk_checks: list[E.JunkCheck] = []
    for j in junk:
        fr, _, _ = region_fractions(j, segments, decisions, 1.5)
        junk_checks.append(E.JunkCheck(region=j, removed=fr["removed"] >= JUNK_MIN_REMOVED,
                                       removed_fraction=round(fr["removed"], 4)))
    junk_removed = sum(1 for x in junk_checks if x.removed)

    over_flag = over_seconds > OVER_REMOVAL_SECONDS
    under_flag = under_seconds > UNDER_REMOVAL_SECONDS

    n_pass = sum(1 for r in case_results if r.passed)
    n_fail = len(case_results) - n_pass
    verdict_fail = (
        n_fail > 0 or beats_preserved < len(beat_checks)
        or junk_removed < len(junk_checks) or over_flag or under_flag
    )
    verdict = "FAIL" if verdict_fail else "PASS"
    summary = (
        f"{n_pass}/{len(case_results)} cases pass; "
        f"{beats_preserved}/{len(beat_checks)} required beats preserved; "
        f"{junk_removed}/{len(junk_checks)} junk regions removed; "
        f"{ambiguous_handled}/{ambiguous_total} ambiguous handled."
    )

    return E.EvaluationResult(
        verdict=verdict, summary=summary,
        n_cases=len(case_results), n_pass=n_pass, n_fail=n_fail,
        false_removals=false_removals, missed_removals=missed_removals,
        ambiguous_total=ambiguous_total, ambiguous_handled=ambiguous_handled,
        required_beats_total=len(beat_checks), required_beats_preserved=beats_preserved,
        junk_total=len(junk_checks), junk_removed=junk_removed,
        over_removal_flag=over_flag, under_removal_flag=under_flag,
        over_removal_seconds=round(over_seconds, 1), under_removal_seconds=round(under_seconds, 1),
        # decision_diff needs the previous-run snapshot path, which this pure scorer doesn't take —
        # the entry point (evaluate.main) fills it in via decision_diff(decisions, prev_path).
        decision_diff={}, cases=case_results, beats=beat_checks, junk=junk_checks,
        warnings=warnings,
    )


def decision_diff(decisions, prev_path: str) -> dict:
    """Diff current actions against the previous run's snapshot (changed / added / removed)."""
    cur = {sid: d.action for sid, d in decisions.items()}
    if not os.path.exists(prev_path):
        return {"first_run": True, "changed": {}, "added": [], "removed": []}
    prev = json.load(open(prev_path, encoding="utf-8"))
    changed = {sid: [prev[sid], cur[sid]] for sid in cur if sid in prev and prev[sid] != cur[sid]}
    added = [sid for sid in cur if sid not in prev]
    removed = [sid for sid in prev if sid not in cur]
    return {"first_run": False, "changed": changed, "added": added, "removed": removed}
