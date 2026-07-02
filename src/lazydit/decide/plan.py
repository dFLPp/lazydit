#!/usr/bin/env python3
"""
plan.py — EditorialPlan handling + deterministic timeline derivation.

The keep-interval builder is the heart of the repair:
    keep_intervals = (kept segments)  + (explicitly-kept gaps)  - (removed/trimmed spans)
Inter-segment gaps default to removed when they are dead air (gap.removable_default, from the VAD)
and kept when they carry speech, unless a gap_decision overrides. Removed/trimmed spans are cut out
of the kept segments (intra-segment trims). This is what the evaluator scores.

Also: legacy_decisions_to_plan() maps the existing per-segment EditorialDecision output into a plan
so the FIRST LLM run can be re-scored under the new evaluator WITHOUT another LLM call.

This module is a library imported by the decide/eval/export stages. The low-level timeline primitives
(interval algebra, ctx loader, span/action resolvers) live in `core.timeline`; this module owns the
plan-specific DERIVATION (timelines from a typed EditorialPlan) and re-exports those primitives.
"""
from __future__ import annotations

from lazydit.core import schemas as S
from lazydit.core import timeline as _TL

# Public aliases used by decide/eval/export callers.
HERE = _TL.HERE
_proposed = _TL._proposed
_span_interval = _TL._span_interval
load_ctx = _TL.load_ctx
merge = _TL.merge
overlap_len = _TL.overlap_len
subtract = _TL.subtract


def _applies_all(d):     # PROPOSED timeline: enact every proposed cut (editorial intent)
    """Predicate for the PROPOSED timeline: enact every proposed cut (editorial intent)."""
    return True


def _applies_safe(d):    # AUTO timeline: only cuts policy marked safe_to_auto_apply (executable)
    """Predicate for the AUTO timeline: enact only cuts policy marked safe_to_auto_apply."""
    return bool(d.safe_to_auto_apply)


def _derive(plan, ctx, applies, vad_silence=None):
    """Build a keep-interval timeline from a typed EditorialPlan. `applies(decision)->bool` decides
    whether a CUT decision is enacted. Segments default kept; inter-segment gaps default removed
    (silence); span remove/trim is subtracted from the kept base. When `vad_silence` is given, each
    span-cut boundary is snapped to the nearest VAD speech edge (whisper word timestamps are noisy
    exactly at cut points — the snap stops cuts clipping word onsets or leaving breath slivers)."""
    seg_dec = {d.segment_id.split("/")[-1]: d for d in plan.segment_decisions}
    # key gap decisions by SHORT id and look them up by short id too (mirroring segments) — gap_id may
    # be stored short (as the model echoed it) or full; either way the keys must match the candidates.
    gap_dec = {d.gap_id.split("/")[-1]: d for d in plan.gap_decisions if d.gap_id}
    removed_segs = {sid for sid, d in seg_dec.items()
                    if d.proposed_action == "remove" and applies(d)}
    base = []
    for s in ctx["segs"]:
        if s["id"].split("/")[-1] not in removed_segs:
            base.append([s["start"], s["end"]])
    for g in ctx["gaps"]:
        prev_s = str(g.get("prev_segment", "")).split("/")[-1]
        next_s = str(g.get("next_segment", "")).split("/")[-1]
        d = gap_dec.get(g["id"].split("/")[-1])
        explicit_keep = d is not None and d.proposed_action == "keep"
        # A gap bracketed by a removed segment is dead air at a cut boundary — drop it, or the
        # silence/pauses around a removed take survive as orphaned junk (e.g. the pre-roll opening).
        # Gaps are INTER-segment by construction (transcribed words always live inside segments), so
        # this can never cut kept words — but an EXPLICIT gap 'keep' decision is authoritative and
        # must survive, and a dropped gap that carried VAD speech is surfaced as a review region by
        # boundary_dropped_speech_gaps() so the drop is never silent.
        if (prev_s in removed_segs or next_s in removed_segs) and not explicit_keep:
            continue
        if d is None:
            kept = not g.get("removable_default", False)   # default-remove dead-air gaps; keep speech gaps
        elif d.proposed_action == "keep":
            kept = True
        else:                                         # proposed remove
            kept = not applies(d)                     # auto-timeline keeps review-only gap removes
        if kept:
            base.append([g["start"], g["end"]])
    base = merge(base)
    edges = _TL.silence_edges(vad_silence) if vad_silence else None
    for spd in plan.span_decisions:
        if spd.proposed_action in S.CUT_ACTIONS and applies(spd):
            iv = _span_interval(spd, ctx)
            if iv:
                a, b = iv
                if edges:
                    a, b = _TL.snap_to_edges(a, b, edges)
                base = subtract(base, a, b)
    return [{"start": round(s, 3), "end": round(e, 3), "source": "derived"} for s, e in merge(base)]


def boundary_dropped_speech_gaps(plan, ctx):
    """Gaps that the PROPOSED derivation drops at a cut boundary (a neighbour segment is removed)
    even though they are NOT provably dead air (removable_default False — VAD heard speech-like
    audio whisper produced no words for) and carry no explicit 'keep'. Callers surface each as a
    review region: the audio is unworded and contextually junk, but the cut must not be silent."""
    seg_dec = {d.segment_id.split("/")[-1]: d for d in plan.segment_decisions}
    removed = {sid for sid, d in seg_dec.items() if d.proposed_action == "remove"}
    gap_dec = {d.gap_id.split("/")[-1]: d for d in plan.gap_decisions if d.gap_id}
    out = []
    for g in ctx["gaps"]:
        prev_s = str(g.get("prev_segment", "")).split("/")[-1]
        next_s = str(g.get("next_segment", "")).split("/")[-1]
        d = gap_dec.get(g["id"].split("/")[-1])
        if (prev_s in removed or next_s in removed) \
                and not g.get("removable_default", False) \
                and not (d is not None and d.proposed_action == "keep"):
            out.append(g)
    return out


def derive_timelines(plan, ctx, vad_silence=None):
    """Derive both timelines from a typed EditorialPlan: (auto_keep_intervals, proposed_keep_intervals).
    auto applies only safe_to_auto_apply cuts (keeps review material); proposed applies all cuts.
    `vad_silence` (the VAD contract's silence list) enables cut-boundary snapping to speech edges."""
    return (_derive(plan, ctx, _applies_safe, vad_silence),
            _derive(plan, ctx, _applies_all, vad_silence))


def derive_keep_intervals(plan, ctx):
    """Back-compat single timeline == the PROPOSED (apply-all-cuts) timeline, from a typed
    EditorialPlan (synthetic / legacy re-score)."""
    return _derive(plan, ctx, _applies_all)


def legacy_decisions_to_plan(dec_json):
    """Map the first per-segment EditorialDecision output into a typed EditorialPlan (segment-level
    only, so we can re-score it under the timeline evaluator with no new LLM call). Legacy trims/flags
    become review regions; the LLM made no span/gap decisions, so those stay empty."""
    plan = S.EditorialPlan(file_id=dec_json.get("file_id", ""),
                           provider=dec_json.get("provider", "") + "+legacy_map")
    for d in dec_json["decisions"]:
        a = d["action"]
        # trim_* with no span info and needs_* both collapse to keep (review captures the flag).
        seg_act = "remove" if a == "remove" else "keep"
        plan.segment_decisions.append(S.SegmentDecision(
            segment_id=d["segment_id"], proposed_action=seg_act, confidence=d.get("confidence", 0.0),
            category=d.get("category", ""), reason=d.get("reason", "")))
        if a in ("needs_human_review", "needs_wider_context"):
            plan.review_regions.append(S.ReviewRegion(reason=f"legacy {a}", linked_ids=[d["segment_id"]]))
    return plan
