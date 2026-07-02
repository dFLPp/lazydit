#!/usr/bin/env python3
"""review.py — turn the plan's review-required removals into Resolve markers, and flag broken ordering.

`_synthesize_review_regions` converts every review-required, non-auto removal into a review_region (the
only thing export renders as a marker), carrying an explicit start/end so export can place it even for
decide-time-injected spans. `check_chapter_order` surfaces the rare case where keeping a LATER take
leaves a chapter out of narrative order in the cut-only, time-ordered timeline (never silently shipped).
"""
from __future__ import annotations

from lazydit.core import schemas as S
from lazydit.decide import plan as PL
from lazydit.decide.transcript import mmss


def _synthesize_review_regions(plan, ctx):
    """Turn every review-required, non-auto removal into a review_region so EXPORT surfaces it as a
    Resolve marker (export renders review_regions only). linked_ids = the cut's own ids + the cited
    counterpart; the reason carries the counterpart so a reviewer sees which take supersedes which. Each
    region also carries an explicit start/end (resolved here while ctx still holds the injected spans),
    so export can place the marker even for decide-time-injected spans its fresh ctx can't resolve."""
    short = lambda x: str(x).split("/")[-1]
    seg_by_short = ctx.get("seg_by_short", {})
    existing = {tuple(sorted(short(i) for i in r.linked_ids)) for r in plan.review_regions}

    def add(own_ids, refs, base_reason, iv):
        # link ONLY the removed take's own ids so export places the marker precisely on it; cite the
        # counterpart in the reason (linking a far counterpart would balloon the marker interval).
        linked = [short(i) for i in own_ids if i]
        if not linked:
            return
        key = tuple(sorted(linked))
        if key in existing:
            return
        existing.add(key)
        reason = base_reason or "removal"
        if refs:
            reason += f" (kept counterpart: {', '.join(short(i) for i in refs)})"
        rr = S.ReviewRegion(reason=reason, linked_ids=linked)
        if iv:
            rr.start, rr.end = round(iv[0], 3), round(iv[1], 3)
        plan.review_regions.append(rr)

    for d in plan.segment_decisions:
        if d.proposed_action == "remove" and d.review_required and not d.safe_to_auto_apply:
            s = seg_by_short.get(short(d.segment_id))
            add([d.segment_id], d.referenced_ids, d.reason, (s["start"], s["end"]) if s else None)
    for d in plan.span_decisions:
        if d.proposed_action in ("remove", "trim") and d.review_required and not d.safe_to_auto_apply:
            own = list(d.word_ids) if d.word_ids else ([d.span_id] if d.span_id else [])
            add(own, d.referenced_ids, d.reason, PL._span_interval(d, ctx))


def check_chapter_order(plan, chapters, ctx):
    """Detect when keeping a LATER take leaves a chapter out of narrative order in the cut-only,
    time-ordered timeline (the pipeline never reorders). Append a loud 'manual reorder needed'
    review_region so the rare case is surfaced, never silently shipped. Returns the count added."""
    short = lambda x: str(x).split("/")[-1]
    seg_dec = {short(d.segment_id): d for d in plan.segment_decisions}
    seg_by_short = ctx["seg_by_short"]
    kept = []                                            # (order_index, label, min_start, kept_short_ids)
    for ch in sorted(chapters, key=lambda c: c["order_index"]):
        starts, ids = [], []
        for sid in ch["segment_ids"]:
            ss = short(sid); s = seg_by_short.get(ss); d = seg_dec.get(ss)
            if s and not (d and d.proposed_action == "remove"):
                starts.append(s["start"]); ids.append(ss)
        if starts:
            kept.append((ch["order_index"], ch["label"], min(starts), ids))
    n = 0
    for i in range(1, len(kept)):
        early, later = kept[i - 1], kept[i]              # early = narratively-earlier chapter
        if early[2] > later[2]:                          # ... but it plays AFTER the next chapter
            plan.review_regions.append(S.ReviewRegion(
                reason=(f"manual reorder needed: chapter '{early[1]}' is narratively before "
                        f"'{later[1]}' but its kept take plays later ({mmss(early[2])} vs "
                        f"{mmss(later[2])}) — the cut is not reordered automatically"),
                linked_ids=early[3]))
            n += 1
    return n
