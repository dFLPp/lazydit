#!/usr/bin/env python3
"""
Standalone, offline test for the decide-layer guard rails (stdlib only):
  * the stable re-export surface of the thin entry modules (decide.decide / prep.asr)
  * plan._derive gap handling at cut boundaries — a speech gap next to ONE removed segment survives;
    dead air and between-two-removals gaps are dropped; an explicit gap 'keep' always wins
  * core.timeline.snap_to_edges — cut boundaries snap to nearby VAD speech edges (bounded ±150ms)
  * decide.batch_call_id — cache id changes when the focus CONTENT changes, not just the id set
  * batch.run_batches allowed_ids_fn — out-of-view segment/word references are dropped, not applied
  * asr_backend.build_candidates / transcribe — explicit --device cuda never falls back to CPU
  * transcript view — segment headers carry conf / delivery tags
  * prep.segmentation.attach_rms + the richer chapter outline — loudness/quiet flags + take-boundary hints

Run:  .venv/bin/python tests/test_decide_guards.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

_FAILURES = []


def check(cond, msg):
    """Print + record one assertion."""
    print(f"  {'ok' if cond else 'NOT OK'}: {msg}")
    if not cond:
        _FAILURES.append(msg)


# ---- re-export surface ----------------------------------------------------------
def test_reexport_surface():
    from lazydit.decide.decide import audible_nonspeech_regions  # noqa: F401
    from lazydit.prep.asr import speech_silence_intervals  # noqa: F401
    check(callable(audible_nonspeech_regions), "decide.decide re-exports audible_nonspeech_regions")
    check(callable(speech_silence_intervals), "prep.asr re-exports speech_silence_intervals")


# ---- derivation gap handling ----------------------------------------------------
def _ctx(segs, gaps, words=()):
    words = list(words)
    return {"file_id": "f", "window_end": 999.0,
            "segs": segs, "seg_by_short": {s["id"].split("/")[-1]: s for s in segs},
            "gaps": gaps, "gap_by_id": {g["id"]: g for g in gaps},
            "spans": [], "microspans": [], "span_by_id": {},
            "words": words,
            "word_by_id": {k: w for w in words for k in (w["id"], w["id"].split("/")[-1])}}


def _seg(i, a, b):
    return {"id": f"f/seg{i:04d}", "start": float(a), "end": float(b)}


def _gap(i, a, b, prev, nxt, removable):
    return {"id": f"gap{i:04d}", "start": float(a), "end": float(b),
            "prev_segment": prev, "next_segment": nxt, "removable_default": removable}


def test_gap_boundary_derivation():
    from lazydit.core import schemas as S
    from lazydit.decide import plan as PL

    segs = [_seg(1, 0, 10), _seg(2, 12, 20), _seg(3, 22, 30)]
    gaps = [_gap(1, 10, 12, "f/seg0001", "f/seg0002", False),   # SPEECH gap at the cut boundary
            _gap(2, 20, 22, "f/seg0002", "f/seg0003", True)]    # dead-air gap at the cut boundary
    ctx = _ctx(segs, gaps)

    def plan_with(remove_ids, gap_decisions=()):
        plan = S.EditorialPlan(file_id="f", provider="test")
        for s in segs:
            act = "remove" if s["id"] in remove_ids else "keep"
            plan.segment_decisions.append(S.SegmentDecision.from_dict(
                {"segment_id": s["id"], "proposed_action": act, "review_required": False, "reason": "r"}))
        for gd in gap_decisions:
            plan.gap_decisions.append(S.GapDecision.from_dict(gd))
        return plan

    # boundary gaps are dropped with the removed take (no orphaned dead air) — but a speech-carrying
    # one must be REPORTED for a review marker, and an explicit 'keep' must survive.
    plan = plan_with({"f/seg0002"})
    kept = PL.derive_keep_intervals(plan, ctx)
    iv = [(k["start"], k["end"]) for k in kept]
    check(not any(a <= 11.0 <= b for a, b in iv) and not any(a <= 20.5 <= b for a, b in iv),
          "both boundary gaps are dropped with the removed take (no orphaned dead air)")
    flagged = PL.boundary_dropped_speech_gaps(plan, ctx)
    check([g["id"] for g in flagged] == ["gap0001"],
          "the SPEECH-carrying dropped boundary gap is reported for a review marker (dead air is not)")

    kept = PL.derive_keep_intervals(plan_with(
        {"f/seg0002"},
        [{"gap_id": "gap0001", "proposed_action": "keep", "review_required": False, "reason": "r"}]), ctx)
    iv = [(k["start"], k["end"]) for k in kept]
    check((0.0, 12.0) in iv, "an explicit gap 'keep' decision overrides the boundary drop")
    plan3 = plan_with({"f/seg0002"},
                      [{"gap_id": "gap0001", "proposed_action": "keep",
                        "review_required": False, "reason": "r"}])
    check(PL.boundary_dropped_speech_gaps(plan3, ctx) == [],
          "an explicitly kept gap is not reported as a silent drop")


# ---- VAD boundary snap ----------------------------------------------------------
def test_snap_to_edges():
    from lazydit.core import timeline as TL
    edges = TL.silence_edges([{"start": 5.0, "end": 6.0}])
    check(edges == [5.0, 6.0], "silence_edges flattens to sorted boundary times")
    check(TL.snap_to_edges(4.9, 6.1, edges) == (5.0, 6.0), "both cut ends snap to edges within 150ms")
    check(TL.snap_to_edges(4.5, 7.0, edges) == (4.5, 7.0), "ends farther than 150ms do not move")
    check(TL.snap_to_edges(5.9, 6.05, edges) == (5.9, 6.05), "a snap that would collapse the cut is refused")

    from lazydit.core import schemas as S
    from lazydit.decide import plan as PL
    segs = [_seg(1, 0, 10)]
    words = [{"id": "f/w0001", "start": 3.05, "end": 4.0},
             {"id": "f/w0002", "start": 4.0, "end": 4.95}]
    ctx = _ctx(segs, [], words)
    plan = S.EditorialPlan(file_id="f", provider="test")
    plan.segment_decisions.append(S.SegmentDecision.from_dict(
        {"segment_id": "f/seg0001", "proposed_action": "keep", "review_required": False, "reason": "r"}))
    plan.span_decisions.append(S.SpanDecision.from_dict(
        {"proposed_action": "remove", "word_ids": ["w0001", "w0002"],
         "review_required": False, "reason": "r"}))
    vad_silence = [{"start": 2.0, "end": 3.0}, {"start": 4.9, "end": 5.5}]
    _auto, proposed = PL.derive_timelines(plan, ctx, vad_silence)
    iv = [(k["start"], k["end"]) for k in proposed]
    check((0.0, 3.0) in iv and (4.9, 10.0) in iv,
          f"span cut boundaries snapped to VAD speech edges (got {iv})")
    _auto, unsnapped = PL.derive_timelines(plan, ctx)
    iv = [(k["start"], k["end"]) for k in unsnapped]
    check((0.0, 3.05) in iv and (4.95, 10.0) in iv, "without VAD the raw word timestamps are used")


# ---- cache id content fingerprint ------------------------------------------------
def test_batch_call_id():
    from lazydit.decide.decide import batch_call_id
    spec = {"ci": 0, "bj": 0, "focus": [{"id": "f/seg0001", "text": "hello world",
                                         "start": 0.0, "end": 1.0}]}
    a = batch_call_id(spec, 3, 3, 8)
    check(a == batch_call_id(dict(spec), 3, 3, 8), "identical spec -> identical cache id")
    spec2 = {"ci": 0, "bj": 0, "focus": [{"id": "f/seg0001", "text": "different words",
                                          "start": 0.0, "end": 1.0}]}
    check(a != batch_call_id(spec2, 3, 3, 8), "same seg ids, DIFFERENT text -> different cache id")
    spec3 = {"ci": 0, "bj": 0, "focus": [{"id": "f/seg0001", "text": "hello world",
                                          "start": 5.0, "end": 6.0}]}
    check(a != batch_call_id(spec3, 3, 3, 8), "same seg ids, DIFFERENT times -> different cache id")
    check(a != batch_call_id(spec, 3, 3, 10), "different batch size -> different cache id")


# ---- out-of-view reference guard --------------------------------------------------
def test_run_batches_scoping():
    from lazydit.decide.batch import run_batches

    class FakeAdapter:
        name = "fake"

        def try_resume(self, call_id, expected):
            return None

        def complete_json(self, call_id, system_text, user_text, schema, expected):
            return {"segment_decisions": [
                        {"segment_id": "seg0001", "proposed_action": "keep",
                         "review_required": False, "reason": "r"},
                        {"segment_id": "seg0099", "proposed_action": "remove",
                         "review_required": False, "reason": "r"}],
                    "span_decisions": [
                        {"proposed_action": "remove", "word_ids": ["w0001", "w0002"],
                         "review_required": False, "reason": "r"},
                        {"proposed_action": "remove", "word_ids": ["w0500"],
                         "review_required": False, "reason": "r"}]}

    seg_by_short = {"seg0001": {}, "seg0099": {}}     # BOTH exist globally — scoping must still drop 0099
    spec = {"ci": 0, "bj": 0, "focus": [{"id": "f/seg0001"}], "context": []}
    res = run_batches(FakeAdapter(), [spec], "sys", lambda s: "user", lambda s: "cid0",
                      {}, seg_by_short, "f", resume=False,
                      allowed_ids_fn=lambda s: {"seg0001", "w0001", "w0002"})
    check(set(res["seg_votes"]) == {"seg0001"},
          "segment_decision for an out-of-view (other-chapter) id is dropped")
    check(len(res["span_votes"]) == 1 and ("w0001", "w0002") in res["span_votes"],
          "span_decision referencing an out-of-view word_id is dropped; in-view span kept")


# ---- explicit CUDA never silently degrades ----------------------------------------
def test_cuda_ladder():
    from lazydit.prep import asr_backend as AB
    check(AB.build_candidates("large-v3", "cuda", 0) == [],
          "explicit cuda with no visible device -> EMPTY ladder (no CPU floor)")
    check(all(d == "cuda" for d, _m, _c in AB.build_candidates("large-v3", "cuda", 1)),
          "explicit cuda ladder is GPU-only")
    check(all(d == "cpu" for d, _m, _c in AB.build_candidates("large-v3", "auto", 0)),
          "auto with no visible device -> CPU ladder")
    lad = AB.build_candidates("large-v3", "auto", 1)
    check(lad[0][0] == "cuda" and lad[-1][0] == "cpu", "auto with a device -> GPU rungs then CPU floor")

    real = AB.cuda_count
    AB.cuda_count = lambda: 0
    try:
        try:
            AB.transcribe("nonexistent.wav", "pt", "large-v3", "cuda")
            check(False, "explicit cuda with no device raises instead of running CPU")
        except RuntimeError as e:
            check("CUDA" in str(e) and "refus" in str(e).lower(),
                  "explicit cuda with no device raises a loud, actionable error")
    finally:
        AB.cuda_count = real


# ---- transcript delivery annotations ----------------------------------------------
def test_transcript_annotations():
    from lazydit.decide.transcript import build_plan_transcript
    seg = {"id": "f/seg0001", "start": 0.0, "end": 5.0, "mean_conf": 0.42,
           "warnings": ["low mean confidence"]}
    out = build_plan_transcript([seg], [], [seg], "intro", lambda s: "", [])
    check("conf=0.42" in out, "segment header shows mean word-confidence")
    check("[low-conf]" in out, "segment header shows the low-conf delivery tag")
    check("DELIVERY" in out or "conf = mean word confidence" in out,
          "prompt view explains the confidence signal")


# ---- loudness envelope + richer chapter outline -----------------------------------
def test_rms_and_outline():
    from lazydit.prep.segmentation import attach_rms, QUIET_MEAN_RMS
    from lazydit.decide.transcript import build_plan_global_outline, build_plan_transcript

    segs = [{"id": "f/seg0001", "start": 0.0, "end": 0.2, "warnings": []},
            {"id": "f/seg0002", "start": 0.2, "end": 0.4, "warnings": []}]
    values = [0.8, 0.9, 1.0, 0.7,      # seg1 frames [0.00..0.20) — loud
              0.05, 0.1, 0.1, 0.05]    # seg2 frames [0.20..0.40) — quiet
    attach_rms(segs, values, 0.05, 0.0)
    check(segs[0].get("peak_rms") == 1.0, "attach_rms sets peak loudness from the frame window")
    check(segs[0].get("mean_rms", 0) >= QUIET_MEAN_RMS and not segs[0]["warnings"],
          "a loud segment gets mean_rms above the quiet threshold and no quiet warning")
    check(segs[1]["mean_rms"] < QUIET_MEAN_RMS and any("quiet" in w for w in segs[1]["warnings"]),
          "a quiet segment is flagged with a quiet-delivery warning")

    gaps = [{"id": "gap0001", "prev_segment": "f/seg0001", "next_segment": "f/seg0002",
             "duration": 5.0}]
    out = build_plan_global_outline(segs, lambda s: "hello", gaps)
    check("long pause 5.0s" in out, "outline marks a long inter-segment pause as a take boundary")
    check("loud=" in out, "outline shows per-segment loudness")

    q = build_plan_transcript([segs[1]], [], [segs[1]], "c", lambda s: "", [])
    check("rms=" in q and "[quiet]" in q, "retake transcript view shows rms + the quiet tag")


def main():
    test_reexport_surface()
    test_gap_boundary_derivation()
    test_snap_to_edges()
    test_batch_call_id()
    test_run_batches_scoping()
    test_cuda_ladder()
    test_transcript_annotations()
    test_rms_and_outline()
    if _FAILURES:
        print(f"FAIL ({len(_FAILURES)}): {_FAILURES}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
