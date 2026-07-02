#!/usr/bin/env python3
"""
Standalone test for STAGE 4: the transcript view (decide.py) + the geometric VAD policy (policy.py),
both ADDITIVE and behind opt-in selectors (transcript view via build_plan_transcript / the
--transcript-view flag; geometric policy via the vad_silence_intervals parameter, default off).

Builds synthetic in-memory data (no private footage, no disk, no network) and asserts:

  * transcript view renders compact `<word_id>: <text>` lines and contains NO ">> ACTIONABLE CUTS"
    highlight (that belongs to the heuristic digest, which the transcript view replaces)
  * vad_geometric_safe is True for a cut entirely inside VAD silence and False for one touching speech
  * apply_policy_plan auto-applies the in-silence span cut and reviews the speech-touching one
  * apply_policy_plan with NO vad intervals fails CLOSED (every cut -> review, nothing auto)

Run:  .venv/bin/python tests/test_transcript_view_policy.py
Stdlib + numpy only. No pytest. No private data.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np  # noqa: F401  (declared dep; confirms the test env, used below)

from lazydit.core import schemas as S
from lazydit.decide import decide as D
from lazydit.decide import policy as P


FILE_ID = "synthetic_clip"


def _word(idx, text, start, end):
    return {"id": f"{FILE_ID}/w{idx:04d}", "file_id": FILE_ID, "idx": idx,
            "text": text, "start": float(start), "end": float(end), "conf": 1.0}


def _segments():
    # two segments, a 2.0s gap between them
    return [
        {"id": f"{FILE_ID}/seg0001", "file_id": FILE_ID, "start": 0.0, "end": 5.0, "beat_ids": []},
        {"id": f"{FILE_ID}/seg0002", "file_id": FILE_ID, "start": 7.0, "end": 11.0, "beat_ids": []},
    ]


def _words():
    # seg0001: 0..5s  (note "uh" filler at ~1.0-1.4s, fully inside a VAD silence we define below)
    # seg0002: 7..11s
    return [
        _word(1, "hoje", 0.10, 0.50),
        _word(2, "vamos", 0.55, 0.95),
        _word(3, "uh", 1.00, 1.40),          # filler, sits inside VAD silence [0.98, 1.45]
        _word(4, "criar", 2.00, 2.50),
        _word(5, "uma", 2.55, 2.90),
        _word(6, "funcao", 3.00, 3.80),
        _word(7, "agora", 7.10, 7.60),
        _word(8, "testando", 7.70, 8.60),
        _word(9, "isso", 8.70, 9.20),
    ]


def _vad_silence():
    # silence windows in source seconds; the "uh" filler [1.00,1.40] sits inside [0.98,1.45];
    # the inter-segment gap [5.0,7.0] is silence; speech regions are everything else.
    return [
        {"start": 0.98, "end": 1.45},
        {"start": 5.00, "end": 7.00},
    ]


def _ctx(segs, words):
    word_by_id = {w["id"]: w for w in words}
    word_by_id.update({k.split("/")[-1]: v for k, v in list(word_by_id.items())})
    return {
        "file_id": FILE_ID, "window_end": 11.0,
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


def test_transcript_view_render():
    segs, words = _segments(), _words()
    # new chapter-based signature: (focus_segs, context_segs, all_segs, chapter_label, beat_text, words, vad)
    txt = D.build_plan_transcript(segs, [], segs, "intro", lambda s: "", words, _vad_silence())
    # word ids rendered as compact "<short_word_id>: <text>" lines
    check("w0001: hoje" in txt, "transcript view renders compact word_id: text lines (w0001: hoje)")
    check("w0003: uh" in txt, "transcript view renders the filler word with its id (w0003: uh)")
    # the digest-only highlight must be absent in transcript view
    check(">> ACTIONABLE CUTS" not in txt, "transcript view contains NO '>> ACTIONABLE CUTS' highlight")
    # globally-adjacent segments note the trimmable VAD gap between them
    check("gap to seg0002" in txt, "transcript view notes the inter-segment VAD gap")
    check("word_ids" in txt, "transcript view instructs proposing cuts as word_ids ranges")
    # chapter framing: label header + DECIDE tag on focus segments
    check("CHAPTER: intro" in txt, "transcript view headers the chapter label")
    check("[DECIDE]" in txt, "transcript view tags focus segments DECIDE")


def test_vad_geometric_safe_helper():
    sil = _vad_silence()
    # a cut entirely inside the [0.98,1.45] silence -> safe
    check(P.vad_geometric_safe((1.00, 1.40), sil) is True,
          "vad_geometric_safe True for a cut entirely inside VAD silence")
    # a cut that overlaps speech (extends past silence into 'criar') -> not safe
    check(P.vad_geometric_safe((1.00, 2.20), sil) is False,
          "vad_geometric_safe False for a cut touching speech")
    # a cut fully in speech -> not safe
    check(P.vad_geometric_safe((2.00, 2.50), sil) is False,
          "vad_geometric_safe False for a cut entirely in speech")
    # no silence supplied -> fail closed
    check(P.vad_geometric_safe((1.00, 1.40), []) is False,
          "vad_geometric_safe fails closed when no silence supplied")


def test_geometric_policy_mode():
    segs, words = _segments(), _words()
    ctx = _ctx(segs, words)
    # span A: word range [w0003] = "uh" filler at [1.00,1.40], inside silence -> auto
    # span B: word range [w0004,w0006] = real speech -> review
    spanA = S.SpanDecision(proposed_action="remove", word_ids=[f"{FILE_ID}/w0003"],
                           review_required=False, confidence=0.9)
    spanB = S.SpanDecision(proposed_action="remove", word_ids=[f"{FILE_ID}/w0004", f"{FILE_ID}/w0006"],
                           review_required=False, confidence=0.9)
    plan = S.EditorialPlan(file_id=FILE_ID, provider="test",
                           segment_decisions=[S.SegmentDecision(segment_id=segs[0]["id"],
                                                                proposed_action="keep")],
                           span_decisions=[spanA, spanB])
    plan, changes = P.apply_policy_plan(plan, ctx, vad_silence_intervals=_vad_silence())
    check(plan.span_decisions[0].safe_to_auto_apply is True,
          "geometric mode: in-silence span cut -> safe_to_auto_apply True")
    check(plan.span_decisions[1].safe_to_auto_apply is False,
          "geometric mode: speech-touching span cut -> safe_to_auto_apply False")
    check(plan.span_decisions[1].review_required is True,
          "geometric mode: speech-touching span cut -> review_required True")


def test_no_vad_fails_closed():
    # With NO vad intervals, policy fails CLOSED: every cut is not auto-applicable and forced to review
    # (nothing is provably non-speech, so nothing auto-applies).
    segs = _segments()
    ctx = {"file_id": FILE_ID, "seg_by_short": {s["id"].split("/")[-1]: s for s in segs},
           "segs": segs, "span_by_id": {}, "gap_by_id": {},
           "word_by_id": {f"{FILE_ID}/w0003": {"id": f"{FILE_ID}/w0003", "start": 1.0, "end": 1.4}}}
    plan = S.EditorialPlan(file_id=FILE_ID, provider="test", span_decisions=[
        S.SpanDecision(proposed_action="remove", word_ids=[f"{FILE_ID}/w0003"], confidence=0.9),
    ])
    plan, _ = P.apply_policy_plan(plan, ctx)          # no vad -> fail closed
    check(plan.span_decisions[0].safe_to_auto_apply is False,
          "no-VAD: cut is NOT auto-applicable (fail closed)")
    check(plan.span_decisions[0].review_required is True,
          "no-VAD: cut forced to review (fail closed)")


if __name__ == "__main__":
    test_transcript_view_render()
    test_vad_geometric_safe_helper()
    test_geometric_policy_mode()
    test_no_vad_fails_closed()
    print("PASS")
    sys.exit(0)
