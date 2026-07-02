#!/usr/bin/env python3
"""
Standalone, offline test for the decide RESOLUTION + batching + resume cache (stdlib only):
  * resolve._resolve_seg / _resolve_span — remove-dominant reconciliation across overlapping windows
  * chapters.chapter_batches — one batch when it fits; sub-batches with x-prev/y-next overlap
  * adapters.base.LLMAdapter.try_resume — reads/validates a cached raw response, None on miss/corrupt/stale

Run:  .venv/bin/python tests/test_decide_resolve.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import json
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit.core import schemas as S  # noqa: E402
from lazydit.decide.adapters.base import LLMAdapter  # noqa: E402
from lazydit.decide.chapters import chapter_batches  # noqa: E402
from lazydit.decide.resolve import _resolve_seg, _resolve_span  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


def _seg(action, conf, review=False):
    return S.SegmentDecision(segment_id="f/seg0001", proposed_action=action, confidence=conf,
                             review_required=review, reason="r")


def _span(action, conf):
    return S.SpanDecision(proposed_action=action, span_id="f/micro0001", confidence=conf, reason="r")


# --- remove-dominant segment resolution -----------------------------------------

def test_resolve_seg():
    check(_resolve_seg([_seg("remove", 0.3)]).proposed_action == "remove", "single vote should stand")
    # confident remove beats an uninformed keep, and is flagged for review
    r = _resolve_seg([_seg("keep", 0.9), _seg("remove", 0.6)])
    check(r.proposed_action == "remove", "confident remove should beat keep")
    check(r.review_required, "remove-over-keep should be review_required")
    # a lone low-confidence remove loses to keep, but the weak signal is surfaced
    r = _resolve_seg([_seg("keep", 0.9), _seg("remove", 0.3)])
    check(r.proposed_action == "keep", "weak lone remove should NOT beat keep")
    check(r.review_required, "weak remove signal should still flag review")
    # two agreeing removes win even when each is individually low-confidence
    r = _resolve_seg([_seg("remove", 0.3), _seg("remove", 0.3)])
    check(r.proposed_action == "remove", "two agreeing removes (n>=2) should win")


# --- remove-dominant span resolution --------------------------------------------

def test_resolve_span():
    check(_resolve_span([_span("trim", 0.2)]).proposed_action == "trim", "single span vote should stand")
    check(_resolve_span([_span("keep", 0.9), _span("remove", 0.6)]).proposed_action == "remove",
          "confident cut should beat keep")
    check(_resolve_span([_span("keep", 0.9), _span("trim", 0.3)]).proposed_action == "keep",
          "weak lone cut should NOT beat keep")
    check(_resolve_span([_span("trim", 0.3), _span("remove", 0.3)]).proposed_action in ("trim", "remove"),
          "two agreeing cuts (n>=2) should win")


# --- chapter batching -----------------------------------------------------------

def _segs(n):
    return [{"id": f"f/seg{i:04d}", "start": float(i), "end": float(i) + 0.5} for i in range(n)]


def test_chapter_batches():
    b = chapter_batches(_segs(3), 5, 3, 3)
    check(len(b) == 1 and len(b[0]["focus"]) == 3 and b[0]["context"] == [],
          "a chapter that fits should be ONE batch with no context")

    segs = _segs(5)
    b = chapter_batches(segs, 2, 1, 1)
    check(len(b) == 3, f"5 segs / max 2 should sub-batch into 3 (got {len(b)})")
    # every segment is in exactly one focus block (a total, non-overlapping focus partition)
    focus_ids = [s["id"] for blk in b for s in blk["focus"]]
    check(sorted(focus_ids) == [s["id"] for s in segs], "focus blocks must partition the chapter exactly")
    # the middle batch carries 1 prev + 1 next of CONTEXT overlap
    check(len(b[1]["context"]) == 2, "middle sub-batch should carry x-prev + y-next context")


# --- resume cache (try_resume) --------------------------------------------------

def _valid_fragment():
    return {"segment_decisions": [
        {"segment_id": "f/seg0001", "proposed_action": "keep", "review_required": False,
         "confidence": 0.5, "reason": "fine"}]}


def test_try_resume():
    tmp = tempfile.mkdtemp(prefix="lazydit_resume_")
    a = LLMAdapter()
    a.trace_dir = tmp                                # validate defaults to validate_plan_batch
    cid = "ch00b00x3y3m8_deadbeef"
    json.dump(_valid_fragment(), open(os.path.join(tmp, f"{cid}.response.json"), "w", encoding="utf-8"))
    out = a.try_resume(cid, ["seg0001"])
    check(out is not None and out["segment_decisions"][0]["segment_id"] == "f/seg0001",
          "try_resume should return the validated cached fragment")
    # missing cache -> None (forces a fresh provider call)
    check(a.try_resume("does_not_exist", ["seg0001"]) is None, "missing cache should give None")
    # corrupt cache -> None
    bad = "ch00b01"
    open(os.path.join(tmp, f"{bad}.response.json"), "w", encoding="utf-8").write("{ not json")
    check(a.try_resume(bad, ["seg0001"]) is None, "corrupt cache should give None")
    # stale cache (valid JSON but missing a now-expected id) -> None, so it is NOT wrongly resumed
    check(a.try_resume(cid, ["seg0001", "seg0099"]) is None,
          "a cache missing a newly-expected id must not resume")


def main():
    test_resolve_seg()
    test_resolve_span()
    test_chapter_batches()
    test_try_resume()
    if _FAILURES:
        print("FAIL")
        for m in _FAILURES:
            print(f"  - {m}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
