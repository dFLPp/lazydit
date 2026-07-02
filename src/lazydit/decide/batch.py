#!/usr/bin/env python3
"""batch.py — execute the per-chapter LLM batches and collect their votes.

Each batch resumes from a cached raw response or calls the provider, then parses the returned fragment
into per-segment / per-span vote lists (an overlapping sub-batch can vote on the same id more than once;
resolve.py reconciles them afterwards). Keeps the provider/resume loop out of the orchestrator."""
from __future__ import annotations

from lazydit.core import schemas as S


def run_batches(adapter, batch_specs, system_text, build_user, cid, schema, seg_by_short, file_id, resume,
                allowed_ids_fn=None):
    """Run every batch spec through the adapter (resume-from-cache or provider call) and accumulate votes.
    Returns a dict: seg_votes {short_id: [SegmentDecision]}, span_votes {key: [SpanDecision]}, gap_list,
    model_regions (model-emitted ReviewRegions), and the failed / pending call-id lists.
    `allowed_ids_fn(spec) -> set[short_id]` scopes references to the batch's OWN view: a decision naming
    a segment/word the batch was never shown is dropped (with a warning) instead of resolving against
    the whole transcript — a typo'd-but-existing id from another chapter would otherwise become a real,
    silently-applied cut."""
    seg_votes, span_votes, gap_list, seen_gaps = {}, {}, [], set()
    model_regions, failed, pending = [], [], []
    for spec in batch_specs:
        focus_short = [s["id"].split("/")[-1] for s in spec["focus"]]
        allowed = allowed_ids_fn(spec) if allowed_ids_fn else None
        call_id = cid(spec)
        out = adapter.try_resume(call_id, focus_short) if resume else None
        if out is not None:                               # finished by a prior run -> no provider call
            print(f"  {call_id}: resumed from cache")
        else:
            try:
                out = adapter.complete_json(call_id, system_text, build_user(spec), schema, focus_short)
            except Exception as e:
                print(f"  {call_id}: ERROR {e}"); failed.append((call_id, str(e))); continue
        if out is None:
            pending.append(call_id); continue
        for d in out.get("segment_decisions", []):
            sid = str(d["segment_id"]).split("/")[-1]
            if sid not in seg_by_short:                   # ignore an id outside this run's segments
                continue
            if allowed is not None and sid not in allowed:
                print(f"  {call_id}: DROPPED segment_decision for out-of-view id {sid}")
                continue
            sd = S.SegmentDecision.from_dict(d); sd.segment_id = f"{file_id}/{sid}"
            seg_votes.setdefault(sid, []).append(sd)
        for d in out.get("span_decisions", []) or []:
            wids = [str(w).split("/")[-1] for w in (d.get("word_ids") or [])]
            if allowed is not None and wids:
                bad = [w for w in wids if w not in allowed]
                if bad:
                    print(f"  {call_id}: DROPPED span_decision referencing out-of-view word_ids "
                          f"{bad[:4]}{' …' if len(bad) > 4 else ''}")
                    continue
            key = d.get("span_id") or tuple(d.get("word_ids", []))
            span_votes.setdefault(key, []).append(S.SpanDecision.from_dict(d))
        for d in out.get("gap_decisions", []) or []:      # prompt says don't emit gaps; tolerate + dedup
            gid = str(d["gap_id"]).split("/")[-1]
            if gid in seen_gaps:
                continue
            seen_gaps.add(gid)
            gd = S.GapDecision.from_dict(d); gd.gap_id = f"{file_id}/{gid}"; gap_list.append(gd)
        for r in out.get("review_regions", []) or []:
            model_regions.append(S.ReviewRegion.from_dict(r))
        print(f"  {call_id}: {len(out.get('segment_decisions', []))} seg, "
              f"{len(out.get('span_decisions', []) or [])} span, "
              f"{len(out.get('review_regions', []) or [])} review")
    return {"seg_votes": seg_votes, "span_votes": span_votes, "gap_list": gap_list,
            "model_regions": model_regions, "failed": failed, "pending": pending}
