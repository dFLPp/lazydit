#!/usr/bin/env python3
"""sections.py — turn an EditorialPlan into the editable timeline + the review-flag model.

`load_keep_intervals` picks the base timeline (auto vs proposed, with legacy/sidecar fallbacks);
`resolve_ids_to_interval` maps a review_region's linked ids to a single source interval (dropping a stray
far-away id that would balloon the marker); `make_remap` projects source time onto the cut timeline;
`build_sections` assembles the flag rows (source + timeline time + severity) that sections.json and the
FCPXML markers consume. This is the plan->geometry layer; the writers live in fcpxml.py."""
from __future__ import annotations

import json
import os

from lazydit.core import timeline as TL  # _proposed; same ID->action math the engine uses


def load_keep_intervals(plan: dict, plan_path: str, which: str) -> list[dict]:
    """The editable base timeline. Prefers auto/proposed_keep_intervals (new dual-timeline plans);
    falls back to the legacy single derived_keep_intervals (older plans where AUTO==PROPOSED), then
    to derived_keep_intervals.json next to the plan. Returns sorted [{start,end}]."""
    key = "auto_keep_intervals" if which == "auto" else "proposed_keep_intervals"
    iv = None
    for k in dict.fromkeys([key, "auto_keep_intervals", "proposed_keep_intervals", "derived_keep_intervals"]):
        if k in plan and plan[k] is not None:
            iv = plan[k]
            break
    if iv is None:
        dk = os.path.join(os.path.dirname(os.path.abspath(plan_path)), "derived_keep_intervals.json")
        if os.path.exists(dk):
            iv = json.load(open(dk, encoding="utf-8")).get("keep_intervals")
    out = [{"start": float(x["start"]), "end": float(x["end"])} for x in (iv or [])]
    return sorted(out, key=lambda r: r["start"])


def resolve_ids_to_interval(linked_ids, ctx, gap_by_short, window=300.0):
    """Resolve a review_region's linked ids to a single source interval. min-start / max-end over the
    ids that resolve (across the four load_ctx indexes — segments, spans/micros/xsp, gaps, words —
    short- or full-id keyed) AFTER dropping stray outliers: a review region is a LOCAL cluster, but
    the LLM occasionally links one far-away id (a distant span resolving thousands of seconds off),
    which would otherwise balloon the interval (and corrupt source_start/end + timeline_start +
    marker placement). Anchor on the median resolved start and keep only ids within `window` seconds
    of it — legitimately wide multi-segment regions stay (their members cluster <~250 s apart) while
    a 1000 s+ stray is dropped. Returns (start, end) or None when nothing resolves."""
    ivs = []
    for x in linked_ids or []:
        sid = str(x).split("/")[-1]
        node = (ctx["seg_by_short"].get(sid) or ctx["span_by_id"].get(sid) or ctx["span_by_id"].get(x)
                or gap_by_short.get(sid) or ctx["gap_by_id"].get(x)
                or ctx["word_by_id"].get(sid) or ctx["word_by_id"].get(x))
        if node and node.get("start") is not None and node.get("end") is not None:
            ivs.append((float(node["start"]), float(node["end"])))
    if not ivs:
        return None
    # Only drop outliers when there are >=3 ids (a real cluster). With 1-2 ids there is no outlier to
    # find, and median-anchoring a 2-id region would discard the earlier half and mis-place the marker.
    if len(ivs) >= 3:
        starts = sorted(s for s, _ in ivs)
        med = starts[len(starts) // 2]
        near = [(s, e) for (s, e) in ivs if abs(s - med) <= window]
        use = near or ivs
    else:
        use = ivs
    return min(s for s, _ in use), max(e for _, e in use)


def build_action_index(plan: dict) -> dict:
    """short id -> proposed_action, so a review_region can be graded by the decisions it links."""
    idx = {}
    for d in plan.get("segment_decisions", []) or []:
        idx[str(d.get("segment_id", "")).split("/")[-1]] = TL._proposed(d)
    for d in plan.get("span_decisions", []) or []:
        act = TL._proposed(d)
        if d.get("span_id"):
            idx[str(d["span_id"]).split("/")[-1]] = act
        for w in d.get("word_ids", []) or []:
            idx[str(w).split("/")[-1]] = act
    for d in plan.get("gap_decisions", []) or []:
        if d.get("gap_id"):
            idx[str(d["gap_id"]).split("/")[-1]] = TL._proposed(d)
    return idx


def severity_of(region: dict, action_idx: dict) -> str:
    """Marker severity for a review_region from its linked actions: cut? > trim > review."""
    acts = {action_idx.get(str(x).split("/")[-1]) for x in region.get("linked_ids", []) or []}
    if "remove" in acts:        # _plan_action only ever yields keep/remove/trim, so "remove" == a cut
        return "cut?"
    if "trim" in acts:
        return "trim"
    return "review"


def make_remap(intervals: list[dict]):
    """source seconds -> timeline seconds over the kept intervals (snap to the next kept interval's
    start when t lands in a removed gap). Returns (remap_fn, total_timeline_seconds)."""
    norm, acc = [], 0.0
    for iv in intervals:
        norm.append((iv["start"], iv["end"], acc))
        acc += iv["end"] - iv["start"]
    total = acc

    def remap(t: float) -> float:
        """Map source time t to its timeline position (snaps gaps to the next clip's start)."""
        for s, e, base in norm:
            if t < s:
                return base                  # in a removed gap -> jump to where playback resumes
            if s <= t <= e:
                return base + (t - s)
        return total

    return remap, total


def build_sections(plan, ctx, intervals, num, den):
    """Resolve every review_region to source+timeline times and a severity. Returns (sections, unresolved, total)."""
    gap_by_short = {g["id"].split("/")[-1]: g for g in ctx.get("gaps", []) if g.get("id")}
    action_idx = build_action_index(plan)
    remap, total = make_remap(intervals)
    sections, unresolved = [], []
    for i, r in enumerate(plan.get("review_regions", []) or []):
        iv = resolve_ids_to_interval(r.get("linked_ids"), ctx, gap_by_short)
        if iv is None and r.get("start") is not None and r.get("end") is not None:
            iv = (float(r["start"]), float(r["end"]))   # fall back to the decide-time interval (injected
            #                                             spans like VAD-silence/audible-non-speech that a
            #                                             freshly loaded ctx cannot resolve by id)
        sev = severity_of(r, action_idx)
        if iv is None:
            unresolved.append({"id": f"rr{i:03d}", "reason": r.get("reason", ""),
                               "linked_ids": r.get("linked_ids", []), "severity": sev})
            continue
        a, b = iv
        sections.append({
            "id": f"rr{i:03d}",
            "source_start": round(a, 3), "source_end": round(b, 3),
            "timeline_start": round(remap(a), 3),
            "severity": sev,
            "reason": r.get("reason", ""),
            "linked_ids": r.get("linked_ids", []),
        })
    sections.sort(key=lambda s: s["source_start"])
    return sections, unresolved, total
