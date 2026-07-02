#!/usr/bin/env python3
"""
policy.py — deterministic post-LLM policy filter (VAD-geometric).

For a typed EditorialPlan it sets `safe_to_auto_apply` PURELY by VAD geometry: a cut whose resolved
interval lies ENTIRELY within VAD non-speech (silence) may auto-apply; any cut that touches speech
(or that no VAD silence confirms) is sent to human review. It NEVER rewrites a proposed_action and
records every flag change for the decision report. This is what keeps the AUTO timeline conservative
(silence / dead-air only) while the PROPOSED timeline still reflects the model's editorial intent.
"""
from __future__ import annotations

from lazydit.core.schemas import CUT_ACTIONS


def vad_geometric_safe(interval, vad_silence_intervals):
    """True iff the cut `interval` (start, end) lies ENTIRELY within VAD non-speech (silence). A cut
    fully contained in silence touches no speech and is geometrically safe to auto-apply; a cut that
    overlaps any speech is not. Empty/None silence -> nothing is provably non-speech -> False (fail
    closed). `vad_silence_intervals` is the VAD contract's silence list ([{"start","end"}, ...])."""
    if interval is None or not vad_silence_intervals:
        return False
    a, b = float(interval[0]), float(interval[1])
    if b - a <= 1e-6:                       # degenerate/empty cut: nothing to remove
        return False
    for s, e in merge_silence(vad_silence_intervals):
        if s - 1e-6 <= a and b <= e + 1e-6:     # entirely inside one silence interval?
            return True
    return False


def merge_silence(intervals):
    """Sort + union overlapping/touching silence intervals into a minimal disjoint [start, end] list
    (so an in-silence test never fails just because the silence was split across adjacent entries)."""
    iv = sorted([[float(x["start"]), float(x["end"])] for x in intervals])
    out = []
    for s, e in iv:
        if out and s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def apply_policy_plan(plan, ctx, vad_silence_intervals=None):
    """Set safe_to_auto_apply / review_required on every decision of a typed EditorialPlan, IN PLACE,
    purely by VAD geometry: a cut entirely inside VAD silence auto-applies; a cut touching speech is
    review_required. With no VAD silence (None/empty) every cut fails closed to review. Never rewrites
    a proposed_action. Returns (plan, changes) where changes records each flag flip for the report."""
    from lazydit.decide import plan as _PL
    sil = vad_silence_intervals or []
    changes = []
    seg_by_short = ctx.get("seg_by_short", {})

    def log(ident, field, frm, to, rule):
        """Record a single field change on a decision for the report."""
        changes.append({"id": str(ident).split("/")[-1], "field": field, "from": frm, "to": to, "rule": rule})

    def force_review(d, ident, kind, rule):
        """Raise review_required on a decision (idempotent) and set a reason if none yet."""
        if not d.review_required:
            log(ident, "review_required", False, True, f"{kind}: {rule}")
            d.review_required = True
        if not str(d.review_reason or "").strip():
            d.review_reason = rule

    def set_safe(d, ident, kind, val, rule):
        """Set a decision's safe_to_auto_apply flag, logging the change when it flips."""
        if bool(d.safe_to_auto_apply) != val:
            log(ident, "safe_to_auto_apply", bool(d.safe_to_auto_apply), val, f"{kind}: {rule}")
        d.safe_to_auto_apply = val

    def is_cut(a):
        """True if a proposed action removes material (shared with plan._derive via CUT_ACTIONS, so
        policy can never gate an action the derivation would not actually enact)."""
        return a in CUT_ACTIONS

    def seg_interval(sd):
        s = seg_by_short.get(str(sd.segment_id).split("/")[-1])
        return (s["start"], s["end"]) if s else None

    def gap_interval(gd):
        g = ctx["gap_by_id"].get(gd.gap_id) or ctx["gap_by_id"].get(str(gd.gap_id).split("/")[-1])
        return (g["start"], g["end"]) if g else None

    def geo(d, ident, kind, iv):
        """Decide safe/review for one cut decision purely by whether its interval is inside VAD silence."""
        safe = is_cut(d.proposed_action) and vad_geometric_safe(iv, sil)
        set_safe(d, ident, kind, safe,
                 "cut inside VAD non-speech (geometry)" if safe
                 else "not auto-applicable (touches speech / not a cut / unresolved)")
        if is_cut(d.proposed_action) and not safe:
            force_review(d, ident, kind, "cut touches VAD speech — geometry requires review")

    for sd in plan.segment_decisions:
        geo(sd, sd.segment_id, "segment", seg_interval(sd))
    for spd in plan.span_decisions:
        ident = spd.span_id or (spd.word_ids or ["span"])[0]
        geo(spd, ident, "span", _PL._span_interval(spd, ctx))
    for gd in plan.gap_decisions:
        geo(gd, gd.gap_id, "gap", gap_interval(gd))
    return plan, changes
