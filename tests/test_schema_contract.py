#!/usr/bin/env python3
"""
Standalone, offline test for the plan WIRE CONTRACT (stdlib only):
  * EditorialPlan.from_dict / to_dict round-trip
  * validate_plan_batch accepts a valid fragment and rejects each contract violation
  * schemas._plan_action normalization (legacy trim_*, unknown -> keep)

Run:  .venv/bin/python tests/test_schema_contract.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit.core import schemas as S  # noqa: E402
from lazydit.decide.adapters.base import SchemaError, validate_plan_batch  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


def expect_raises(fn, msg):
    """Record a failure unless fn() raises SchemaError."""
    try:
        fn()
    except SchemaError:
        return
    except Exception as e:                       # wrong exception type is also a failure
        _FAILURES.append(f"{msg} (raised {type(e).__name__}, expected SchemaError)")
        return
    _FAILURES.append(f"{msg} (did not raise)")


def _valid_fragment():
    """A schema-valid plan fragment for segment seg0001 (and one span)."""
    return {
        "segment_decisions": [
            {"segment_id": "f/seg0001", "proposed_action": "remove", "review_required": True,
             "review_reason": "superseded by the clean redo", "confidence": 0.9,
             "reason": "worse take", "referenced_ids": ["f/seg0002"]},
        ],
        "span_decisions": [
            {"span_id": "f/micro0001", "proposed_action": "trim", "review_required": False,
             "confidence": 0.7, "reason": "trailing filler"},
        ],
        "gap_decisions": [],
        "review_regions": [],
    }


# --- round-trip -----------------------------------------------------------------

def test_round_trip():
    d = {
        "file_id": "f", "provider": "p",
        "segment_decisions": [
            {"segment_id": "f/seg0001", "proposed_action": "remove", "review_required": True,
             "review_reason": "r", "confidence": 0.8, "category": "retake", "reason": "x",
             "referenced_ids": ["f/seg0002"]}],
        "span_decisions": [
            {"span_id": "f/micro0001", "word_ids": ["f/w0001", "f/w0002"], "proposed_action": "trim",
             "review_required": False, "confidence": 0.5, "reason": "y", "referenced_ids": []}],
        "gap_decisions": [
            {"gap_id": "f/gap0001", "proposed_action": "remove", "review_required": False,
             "confidence": 1.0, "reason": "dead air"}],
        "review_regions": [{"reason": "check", "linked_ids": ["f/seg0001"], "start": 1.0, "end": 2.0}],
    }
    plan = S.EditorialPlan.from_dict(d)
    rt = plan.to_dict()
    plan2 = S.EditorialPlan.from_dict(rt)        # to_dict must be re-parseable (stable wire format)
    check(len(plan2.segment_decisions) == 1 and plan2.segment_decisions[0].proposed_action == "remove",
          "round-trip lost the segment decision")
    check(plan2.segment_decisions[0].referenced_ids == ["f/seg0002"], "round-trip lost referenced_ids")
    check(plan2.span_decisions[0].word_ids == ["f/w0001", "f/w0002"], "round-trip lost span word_ids")
    check(plan2.gap_decisions[0].gap_id == "f/gap0001", "round-trip lost the gap decision")
    check(plan2.review_regions[0].linked_ids == ["f/seg0001"], "round-trip lost the review region")


# --- validator: the happy path --------------------------------------------------

def test_validator_accepts_valid():
    try:
        out = validate_plan_batch(_valid_fragment(), ["seg0001"])
        check(out is not None, "validator returned None for a valid fragment")
    except Exception as e:
        _FAILURES.append(f"valid fragment rejected: {e}")


# --- validator: each contract violation -----------------------------------------

def test_validator_rejects():
    def mutate(**seg_over):
        f = _valid_fragment()
        f["segment_decisions"][0].update(seg_over)
        return f

    # missing the required segment decision
    expect_raises(lambda: validate_plan_batch(_valid_fragment(), ["seg0001", "seg0099"]),
                  "validator accepted a fragment missing a required segment")
    # review_required absent
    def drop_rr():
        f = _valid_fragment(); f["segment_decisions"][0].pop("review_required"); return f
    expect_raises(lambda: validate_plan_batch(drop_rr(), ["seg0001"]),
                  "validator accepted a decision with no review_required")
    # confidence not numeric
    expect_raises(lambda: validate_plan_batch(mutate(confidence="high"), ["seg0001"]),
                  "validator accepted non-numeric confidence")
    # segment_id is a timestamp, not an id
    expect_raises(lambda: validate_plan_batch(mutate(segment_id="1:23"), ["seg0001"]),
                  "validator accepted a timestamp as segment_id")
    # empty reason
    expect_raises(lambda: validate_plan_batch(mutate(reason="  "), ["seg0001"]),
                  "validator accepted an empty reason")
    # review_required true but no review_reason
    expect_raises(lambda: validate_plan_batch(mutate(review_required=True, review_reason=""), ["seg0001"]),
                  "validator accepted review_required=true with no review_reason")
    # referenced_ids carries a timestamp
    expect_raises(lambda: validate_plan_batch(mutate(referenced_ids=["0:42"]), ["seg0001"]),
                  "validator accepted a timestamp in referenced_ids")
    # the model must NOT emit a derived timeline
    def with_derived():
        f = _valid_fragment(); f["auto_keep_intervals"] = [{"start": 0, "end": 1}]; return f
    expect_raises(lambda: validate_plan_batch(with_derived(), ["seg0001"]),
                  "validator accepted a model-emitted derived timeline")


# --- _plan_action normalization -------------------------------------------------

def test_plan_action():
    check(S._plan_action({"proposed_action": "remove"}) == "remove", "remove not preserved")
    check(S._plan_action({"proposed_action": "trim"}) == "trim", "trim not preserved")
    check(S._plan_action({"action": "trim_start"}) == "trim", "legacy trim_start -> trim failed")
    check(S._plan_action({"action": "trim_middle"}) == "trim", "legacy trim_middle -> trim failed")
    check(S._plan_action({"proposed_action": "needs_human_review"}) == "keep", "needs_* -> keep failed")
    check(S._plan_action({"proposed_action": "split"}) == "keep", "vestigial split -> keep failed")
    check(S._plan_action({"proposed_action": "bogus"}) == "keep", "unknown action -> keep failed")
    check(S._plan_action({}) == "keep", "missing action -> keep failed")


def main():
    test_round_trip()
    test_validator_accepts_valid()
    test_validator_rejects()
    test_plan_action()
    if _FAILURES:
        print("FAIL")
        for m in _FAILURES:
            print(f"  - {m}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
