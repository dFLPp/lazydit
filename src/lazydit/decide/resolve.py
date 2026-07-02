#!/usr/bin/env python3
"""resolve.py — reconcile conflicting decisions for one segment/span seen across overlapping sub-batches.

When a chapter is sub-batched with context overlap, the same segment or word-range can be judged by more
than one call. These resolvers are REMOVE-DOMINANT: an informed, confident (or repeatedly-agreed) cut
beats an uninformed keep that simply found no reason here, and the losing signal is surfaced as
review_required rather than silently dropped. Operate on decision objects only (no I/O)."""
from __future__ import annotations


def _resolve_seg(votes):
    """Resolve possibly-conflicting SegmentDecisions for one segment across overlapping sub-batches.
    A single vote stands. Otherwise a remove wins over keep when it is confident (>=0.5) or agreed by
    >=2 windows — an UNINFORMED keep (one that simply found no reason here) must not veto an INFORMED
    remove. Records the tally in review_reason; a lone low-confidence remove downgrades to keep+review."""
    if len(votes) == 1:
        return votes[0]
    removes = [v for v in votes if v.proposed_action == "remove"]
    n_rm, n_kp = len(removes), len(votes) - len(removes)
    if removes and (max(v.confidence for v in removes) >= 0.5 or n_rm >= 2):
        best = max(removes, key=lambda v: v.confidence)
        if n_kp:
            best.review_required = True
            best.review_reason = ((best.review_reason or "retake removal")
                                  + f" [{n_rm} remove / {n_kp} keep across comparison windows]")
        return best
    keeps = [v for v in votes if v.proposed_action == "keep"]
    best = max(keeps, key=lambda v: v.confidence) if keeps else max(votes, key=lambda v: v.confidence)
    if removes:                                          # surface the weak remove signal without cutting
        best.review_required = True
        best.review_reason = ((best.review_reason or "")
                              + " [a comparison window proposed removing this take (low confidence) — "
                                "verify]").strip()
    return best


def _resolve_span(votes):
    """Resolve conflicting SpanDecisions on the same word range across sub-batches (remove/trim is the
    cut). A single vote stands; otherwise a confident or 2+-agreed cut wins over keep."""
    if len(votes) == 1:
        return votes[0]
    cuts = [v for v in votes if v.proposed_action in ("remove", "trim")]
    n_cut, n_keep = len(cuts), len(votes) - len(cuts)
    if cuts and (max(v.confidence for v in cuts) >= 0.5 or n_cut >= 2):
        best = max(cuts, key=lambda v: v.confidence)
        if n_keep:
            best.review_required = True
            best.review_reason = ((best.review_reason or "retake trim")
                                  + f" [{n_cut} cut / {n_keep} keep across windows]")
        return best
    keeps = [v for v in votes if v.proposed_action == "keep"]
    return max(keeps, key=lambda v: v.confidence) if keeps else max(votes, key=lambda v: v.confidence)
