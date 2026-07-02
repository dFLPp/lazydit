#!/usr/bin/env python3
"""
Standalone test for chapter-based RETAKE detection (decide.py + chapters.py).

Models the real failure mode: the speaker records "problem 1" (a flubbed take), then "problem 2", then
RE-RECORDS "problem 1" cleanly — so the two takes of problem 1 are FAR APART and a different chapter
sits between them. Builds synthetic in-memory data (no footage, no network) and asserts:

  * build_plan_transcript groups one CHAPTER's takes together (both problem-1 takes), excludes the
    other chapter's words, and flags the two takes as NON-ADJACENT (separated by other content)
  * removing the worse take (segment_decision remove, referenced_ids -> the better take) drops it from
    the PROPOSED timeline while the AUTO timeline KEEPS it (review-first: speech removals never auto-apply)
  * that removal is review_required and is synthesized into a review_region citing the counterpart
  * manual chapters map non-contiguous time ranges to the right segment sets; anything unclaimed falls
    to a 'misc' chapter (total partition)
  * overlapping-window votes resolve remove-dominant (an informed remove beats an uninformed keep)
  * a kept LATER take that leaves a chapter out of narrative order is flagged for manual reorder

Run:  .venv/bin/python tests/test_chapter_retake.py
Stdlib only. No pytest. No private data.
"""
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from lazydit.core import schemas as S
from lazydit.decide import decide as D
from lazydit.decide import policy as P
from lazydit.decide import plan as PL
from lazydit.decide import chapters as CH


FILE_ID = "synthetic_clip"


def _word(idx, text, start, end):
    return {"id": f"{FILE_ID}/w{idx:04d}", "file_id": FILE_ID, "idx": idx,
            "text": text, "start": float(start), "end": float(end), "conf": 1.0}


def _seg(n, start, end):
    return {"id": f"{FILE_ID}/seg{n:04d}", "file_id": FILE_ID, "start": float(start),
            "end": float(end), "beat_ids": []}


def _segments():
    # intro [0-8], problem-1 take 1 (flub) [10-20], problem-2 [22-40], problem-1 take 2 (redo) [42-52]
    return [_seg(0, 0, 8), _seg(1, 10, 20), _seg(2, 22, 40), _seg(3, 42, 52)]


def _words():
    return [
        _word(1, "ola", 1.0, 1.5),                                  # intro
        _word(10, "vamos", 10.5, 11.0), _word(11, "criar", 11.5, 12.0),   # problem-1 take 1 (flub)
        _word(20, "problema", 23.0, 23.5), _word(21, "dois", 24.0, 24.5),  # problem-2
        _word(30, "vamos", 42.5, 43.0), _word(31, "criar", 43.5, 44.0),   # problem-1 take 2 (redo)
    ]


def _ctx(segs, words):
    word_by_id = {w["id"]: w for w in words}
    word_by_id.update({k.split("/")[-1]: v for k, v in list(word_by_id.items())})
    return {
        "file_id": FILE_ID, "window_end": 52.0,
        "seg_by_short": {s["id"].split("/")[-1]: s for s in segs}, "segs": segs,
        "span_by_id": {}, "spans": [], "microspans": [],
        "gap_by_id": {}, "gaps": [],
        "word_by_id": word_by_id, "words": words,
    }


def check(cond, msg):
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    print(f"  ok: {msg}")


def _covers(intervals, t):
    return any(i["start"] <= t <= i["end"] for i in intervals)


def test_chapter_groups_takes_together():
    segs, words = _segments(), _words()
    segA, segC = segs[1], segs[3]                    # the two problem-1 takes
    # chapter "problem 1" focuses BOTH takes; problem-2 (segs[2]) is a DIFFERENT chapter, excluded
    txt = D.build_plan_transcript([segA, segC], [], segs, "problem 1", lambda s: "", words, [])
    check("CHAPTER: problem 1" in txt, "renders the chapter label header")
    check("w0010" in txt and "w0030" in txt, "renders BOTH problem-1 takes in one comparison view")
    check("w0020" not in txt, "excludes the other chapter's (problem-2) words")
    check("NON-ADJACENT" in txt, "flags the two takes as non-adjacent (a re-record, content between)")
    check("[DECIDE]" in txt, "tags the focus takes DECIDE")


def test_retake_derive_and_review():
    segs, words = _segments(), _words()
    ctx = _ctx(segs, words)
    segA, segC = segs[1], segs[3]
    # remove the flubbed take A, citing the clean redo C as the surviving counterpart
    plan = S.EditorialPlan(file_id=FILE_ID, provider="test", segment_decisions=[
        S.SegmentDecision(segment_id=segA["id"], proposed_action="remove", confidence=0.9,
                          reason="flubbed first take of problem 1", referenced_ids=[segC["id"]]),
    ])
    plan, _ = P.apply_policy_plan(plan, ctx, vad_silence_intervals=[])   # no silence -> speech remove
    a = plan.segment_decisions[0]
    check(a.review_required is True and a.safe_to_auto_apply is False,
          "a whole-segment speech removal is review_required and NOT auto-applied (review-first)")

    auto, proposed = PL.derive_timelines(plan, ctx)
    check(not _covers(proposed, 15.0), "PROPOSED timeline DROPS the removed take A (~15s)")
    check(_covers(proposed, 47.0), "PROPOSED timeline KEEPS the surviving redo C (~47s)")
    check(_covers(proposed, 31.0), "PROPOSED timeline keeps the unrelated problem-2 (~31s)")
    check(_covers(auto, 15.0), "AUTO timeline KEEPS take A (the speech removal is review-only)")

    D._synthesize_review_regions(plan, ctx)
    short = lambda x: x.split("/")[-1]
    hit = [r for r in plan.review_regions if short(segA["id"]) in [short(i) for i in r.linked_ids]]
    check(len(hit) == 1, "the removal is synthesized into ONE review_region on the removed take")
    # marker lands precisely on the removed take (own id only); the counterpart is cited in the reason
    check([short(i) for i in hit[0].linked_ids] == [short(segA["id"])],
          "the synthesized region links ONLY the removed take (precise marker placement)")
    check(short(segC["id"]) in hit[0].reason and "counterpart" in hit[0].reason,
          "the synthesized region's reason cites the kept counterpart (segC)")
    check(hit[0].start is not None and hit[0].end is not None,
          "synthesized region carries explicit start/end so export can place the marker")


def test_manual_chapters_map_and_partition():
    segs = _segments()
    # non-contiguous "problem 1" (two takes); "problem 2" left for the partition to fill as misc
    doc = {"chapters": [
        {"id": "ch_p1", "label": "problem 1", "ranges": [["0:10", "0:20"], ["0:42", "0:52"]]},
        {"id": "ch_intro", "label": "intro", "ranges": [["0:00", "0:08"]]},
    ]}
    amap = CH.assign_from_manual(doc, segs)
    short = lambda x: x.split("/")[-1]
    check(amap[segs[1]["id"]] == "problem 1" and amap[segs[3]["id"]] == "problem 1",
          "manual ranges map BOTH non-contiguous problem-1 takes to one chapter")
    check(amap[segs[0]["id"]] == "intro", "manual range maps the intro segment")
    check(segs[2]["id"] not in amap, "an unclaimed segment is left for the partition to fill")

    out_dir = tempfile.mkdtemp(prefix="lazydit_ch_")
    chapters = CH.resolve_chapters(segs, doc, None, "both", lambda ss: "", True,
                                   FILE_ID, "test", out_dir)
    by_label = {c["label"]: c for c in chapters}
    check("problem 1" in by_label and len(by_label["problem 1"]["segment_ids"]) == 2,
          "resolve_chapters groups the two problem-1 takes into one chapter")
    check("misc" in by_label and short(segs[2]["id"]) in [short(i) for i in by_label["misc"]["segment_ids"]],
          "the unclaimed segment falls to a 'misc' chapter (total partition)")
    check(by_label["intro"]["order_index"] < by_label["problem 1"]["order_index"],
          "chapters are ordered by first timeline appearance (intro before problem 1)")
    check(os.path.exists(os.path.join(out_dir, "chapters.json")), "resolve_chapters writes chapters.json")


def _segdec(action, conf):
    return S.SegmentDecision(segment_id=f"{FILE_ID}/seg0001", proposed_action=action, confidence=conf)


def test_resolve_remove_dominant():
    # informed remove beats an uninformed keep
    check(D._resolve_seg([_segdec("keep", 0.2), _segdec("remove", 0.8)]).proposed_action == "remove",
          "remove-wins: a confident remove beats a keep across windows")
    # two agreeing removes win even when each is low-confidence
    check(D._resolve_seg([_segdec("keep", 0.4), _segdec("remove", 0.3),
                          _segdec("remove", 0.3)]).proposed_action == "remove",
          "remove-wins: two agreeing low-confidence removes still win")
    # a single low-confidence remove against a confident keep downgrades to keep + review (not a cut)
    weak = D._resolve_seg([_segdec("keep", 0.9), _segdec("remove", 0.3)])
    check(weak.proposed_action == "keep" and weak.review_required is True,
          "remove-wins: a lone low-confidence remove downgrades to keep+review (surfaced, not cut)")
    # a single vote always stands as-is
    check(D._resolve_seg([_segdec("remove", 0.3)]).proposed_action == "remove",
          "a single decision stands unchanged (no floor on the sole decider)")


def test_chapter_order_reorder_flag():
    segs = _segments()
    ctx = _ctx(segs, _words())
    short = lambda x: x.split("/")[-1]
    chapters = [
        {"id": "ch00", "label": "intro", "order_index": 0, "segment_ids": [segs[0]["id"]]},
        {"id": "ch01", "label": "problem 1", "order_index": 1, "segment_ids": [segs[1]["id"], segs[3]["id"]]},
        {"id": "ch02", "label": "problem 2", "order_index": 2, "segment_ids": [segs[2]["id"]]},
    ]
    # keep the LATER problem-1 take (segC @42s), remove the earlier one (segA @10s)
    plan = S.EditorialPlan(file_id=FILE_ID, provider="test", segment_decisions=[
        S.SegmentDecision(segment_id=segs[1]["id"], proposed_action="remove", confidence=0.9,
                          reason="kept the redo"),
    ])
    n = D.check_chapter_order(plan, chapters, ctx)
    check(n == 1, "out-of-order chapter (kept later take) raises exactly one reorder flag")
    flag = [r for r in plan.review_regions if "manual reorder needed" in r.reason]
    check(len(flag) == 1 and "problem 1" in flag[0].reason,
          "the reorder flag names the chapter that plays out of narrative order")


def test_audible_nonspeech_detector():
    # 'a'[0-1] then 'b'[3-4]: a 2s no-word gap [1,3]; VAD silence only covers [1,1.5] -> 25% silent ->
    # AUDIBLE non-speech (a cough/mumble the LLM can't see). A gap that IS mostly silence is NOT flagged.
    words = [{"id": "f/w0", "start": 0.0, "end": 1.0}, {"id": "f/w1", "start": 3.0, "end": 4.0}]
    r = D.audible_nonspeech_regions(words, [{"start": 1.0, "end": 1.5}], min_gap=0.5)
    check(r == [(1.0, 3.0, 2.0)], "audible non-speech region detected (no words, mostly not silence)")
    r2 = D.audible_nonspeech_regions(words, [{"start": 1.0, "end": 3.0}], min_gap=0.5)
    check(r2 == [], "a no-word gap that IS VAD silence is NOT flagged (VAD auto-trims it)")
    r3 = D.audible_nonspeech_regions(
        [{"id": "f/w0", "start": 0.0, "end": 1.0}, {"id": "f/w1", "start": 1.2, "end": 2.0}], [], min_gap=0.5)
    check(r3 == [], "a sub-threshold gap (< min_gap) is ignored")


def test_orphaned_gap_dropped():
    # segA[0-2] removed, segB[10-12] kept; the gap [2-10] between them is normally kept (removable_default
    # False) but must be DROPPED because a neighbour was removed (Fix A: no orphaned pre-roll dead air).
    ctx = {"segs": [{"id": "f/seg0", "start": 0.0, "end": 2.0}, {"id": "f/seg1", "start": 10.0, "end": 12.0}],
           "gaps": [{"id": "f/gap0", "start": 2.0, "end": 10.0, "prev_segment": "f/seg0",
                     "next_segment": "f/seg1", "removable_default": False}],
           "span_by_id": {}, "word_by_id": {}}
    plan = S.EditorialPlan(file_id="f", segment_decisions=[
        S.SegmentDecision(segment_id="f/seg0", proposed_action="remove", safe_to_auto_apply=True)])
    iv = PL._derive(plan, ctx, lambda d: True)
    cov = lambda t: any(i["start"] <= t <= i["end"] for i in iv)
    check(not cov(1.0), "removed segment is gone from the timeline")
    check(not cov(6.0), "gap orphaned by the removed segment is DROPPED (no leftover dead air)")
    check(cov(11.0), "the kept neighbour segment survives")


if __name__ == "__main__":
    test_chapter_groups_takes_together()
    test_retake_derive_and_review()
    test_manual_chapters_map_and_partition()
    test_resolve_remove_dominant()
    test_chapter_order_reorder_flag()
    test_audible_nonspeech_detector()
    test_orphaned_gap_dropped()
    print("PASS")
    sys.exit(0)
