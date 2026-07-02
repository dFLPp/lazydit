#!/usr/bin/env python3
"""report.py — write decision_report.md for the editorial plan pass.

A human-readable summary of one plan pass: counts (incl. chapters), the proposed cuts/trims in time
order, and a review/auto-apply breakdown. Derived entirely from the plan + ctx — no hardcoded landmark
times — so it always reflects what the pass actually decided. Not consumed by any later stage."""
from __future__ import annotations

import os
from collections import Counter

from lazydit.decide import plan as PL
from lazydit.decide.transcript import mmss


def write_plan_report(out_dir, segs, ctx, beat_text, plan, policy_changes, provider, chapters=None):
    """Write decision_report.md for the plan pass: summary counts (incl. chapters), the proposed
    cuts/trims in time order, and a review/auto-apply summary."""
    short = lambda x: str(x).split("/")[-1]
    span_by_id = ctx["span_by_id"]; gap_by_id = ctx["gap_by_id"]
    alld = plan.segment_decisions + plan.span_decisions + plan.gap_decisions
    sac = Counter(d.proposed_action for d in plan.segment_decisions)
    spac = Counter(d.proposed_action for d in plan.span_decisions)
    gac = Counter(d.proposed_action for d in plan.gap_decisions)
    n_review = sum(1 for d in alld if d.review_required)
    n_safe = sum(1 for d in alld if d.safe_to_auto_apply)
    conf = [d.confidence for d in plan.segment_decisions]

    def flags(d):
        return ("review" if d.review_required else "no-review") + ("/AUTO" if d.safe_to_auto_apply else "")

    L = ["# Decision Report (review-semantics, AUTO vs PROPOSED)", "",
         f"> Provider: **{provider}**. The model emits proposed_action + review_required; deterministic "
         "policy sets safe_to_auto_apply; two timelines are derived (auto-applicable vs all-proposed).",
         "", "## 1. Summary", ""]
    if chapters is not None:
        L.append(f"- chapters: {len(chapters)} — {[c['label'] for c in chapters][:12]}")
    L += [f"- segments: {len(plan.segment_decisions)} — proposed {dict(sac)}",
          f"- span decisions: {len(plan.span_decisions)} — proposed {dict(spac)}",
          f"- gap decisions: {len(plan.gap_decisions)} — proposed {dict(gac)}",
          f"- review regions: {len(plan.review_regions)}",
          f"- review_required (all decisions): {n_review} | safe_to_auto_apply: {n_safe}",
          f"- segment confidence mean/min: {sum(conf)/max(len(conf),1):.2f} / {min(conf) if conf else 0:.2f}",
          f"- policy changes: {len(policy_changes)}", ""]

    # 2. Proposed non-keep decisions in time order — derived from the plan (no hardcoded landmarks).
    seg_by_short = {short(s["id"]): s for s in segs}
    proposed = []
    for d in plan.segment_decisions:
        s = seg_by_short.get(short(d.segment_id))
        if s and d.proposed_action != "keep":
            proposed.append((s["start"], s["end"], "segment", short(d.segment_id), d))
    for d in plan.span_decisions:
        if d.proposed_action == "keep":
            continue
        sp = span_by_id.get(d.span_id)
        if sp:
            proposed.append((sp["start"], sp["end"], f"span/{sp['type']}", short(d.span_id), d))
        else:                                          # transcript-view word-range cut (span_id is None)
            iv = PL._span_interval(d, ctx)
            if iv:
                wid = f"{short(d.word_ids[0])}..{short(d.word_ids[-1])}" if d.word_ids else "word-range"
                proposed.append((iv[0], iv[1], "span/word-range", wid, d))
    for d in plan.gap_decisions:
        gp = gap_by_id.get(d.gap_id)
        if gp and d.proposed_action != "keep":
            proposed.append((gp["start"], gp["end"], "gap", short(d.gap_id), d))
    proposed.sort(key=lambda x: x[0])
    L += ["## 2. Proposed cuts & trims (time order)", "",
          f"> {len(proposed)} non-keep decisions the model proposed, in time order (capped at 25). "
          "Selected from the plan — no hardcoded landmark times.", ""]
    for st, en, kind, sid, d in proposed[:25]:
        L.append(f"- `{sid}` ({kind}, {mmss(st)}-{mmss(en)}) → **{d.proposed_action}** [{flags(d)}] "
                 f"(conf {d.confidence:.2f})  reason: {d.reason}")
    if not proposed:
        L.append("_(model proposed no cuts/trims)_")
    L += [""]

    # 3. Review & auto-apply summary (data-driven).
    review_gated = [d for d in alld if d.proposed_action != "keep" and d.review_required
                    and not d.safe_to_auto_apply]
    auto_applied = [d for d in alld if d.proposed_action != "keep" and d.safe_to_auto_apply]
    L += ["## 3. Review & auto-apply summary", "",
          f"- proposed non-keep decisions: {len(proposed)} "
          f"(segments {sum(1 for x in proposed if x[2] == 'segment')}, "
          f"spans {sum(1 for x in proposed if x[2].startswith('span'))}, "
          f"gaps {sum(1 for x in proposed if x[2] == 'gap')})",
          f"- auto-applied (safe_to_auto_apply): {len(auto_applied)}",
          f"- review-gated (held out of AUTO): {len(review_gated)}",
          f"- review regions (model + synthesized removals + reorder flags): {len(plan.review_regions)}", ""]
    for r in plan.review_regions[:8]:
        L.append(f"  - {r.reason}")
    L += [""]
    open(os.path.join(out_dir, "decision_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
