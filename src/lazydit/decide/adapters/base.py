"""Shared adapter base: the interface + the ONE schema validator every provider must pass through."""
from __future__ import annotations

import json
import os
import re

from lazydit.core import schemas as S


class SchemaError(Exception):
    """Raised when an LLM response is missing fields, uses bad enums, or invents timestamps."""


_TS = re.compile(r"^\s*\d{1,3}:\d{2}\s*$")        # mm:ss
_NUM = re.compile(r"^\s*-?\d+(\.\d+)?\s*$")        # bare number


def _id_like(x) -> bool:
    """True if x looks like a reference ID — a non-empty string that is not a timestamp or bare number."""
    return isinstance(x, str) and bool(x) and not _TS.match(x) and not _NUM.match(x)


def validate_plan_batch(obj, expected_short_ids):
    """Validate an EditorialPlan FRAGMENT under review-as-modifier semantics.
    Each decision carries a proposed_action (segment/gap: keep|remove; span: keep|remove|trim) PLUS a
    review_required boolean modifier (with review_reason when True) — needs_human_review is no
    longer an action. The model references IDs only and must NOT emit timestamps, safe_to_auto_apply
    (policy owns that), or any derived timeline. Raises SchemaError; returns the validated dict."""
    if not isinstance(obj, dict):
        raise SchemaError("response must be a JSON object")
    for forbidden in ("derived_keep_intervals", "auto_keep_intervals", "proposed_keep_intervals"):
        if forbidden in obj:
            raise SchemaError(f"LLM must NOT output {forbidden} (derived deterministically)")
    for key in ("segment_decisions", "span_decisions", "gap_decisions", "review_regions"):
        if key in obj and not isinstance(obj[key], list):
            raise SchemaError(f"'{key}' must be an array")
    seg = obj.get("segment_decisions")
    if not isinstance(seg, list):
        raise SchemaError("response must contain a 'segment_decisions' array")

    def check_action(a, allowed, kind):
        if a == "needs_human_review":
            raise SchemaError(f"needs_human_review is no longer a {kind} action — set proposed_action "
                              "to the intended edit and review_required=true instead")
        if a not in allowed:
            raise SchemaError(f"invalid {kind} proposed_action '{a}' (allowed {allowed})")

    def check_review(d):
        # the schema marks review_required REQUIRED on every decision; enforce PRESENCE here too so a
        # text-provider removal meant to be flagged can't land with review_required silently false.
        if "review_required" not in d:
            raise SchemaError(f"review_required is required on every decision: {str(d)[:120]}")
        rr = d["review_required"]
        if not isinstance(rr, bool):
            raise SchemaError(f"review_required must be a boolean: {str(d)[:120]}")
        if rr and not str(d.get("review_reason", "")).strip():
            raise SchemaError(f"review_reason is required when review_required=true: {str(d)[:120]}")

    def check_num(d):
        # type-check confidence so a non-numeric value cannot pass the validator and then crash the
        # downstream float(...) in from_dict (the validator is the contract — coercion must be safe).
        v = d.get("confidence")
        if v is not None and (isinstance(v, bool)
                              or not (isinstance(v, (int, float)) or (isinstance(v, str) and _NUM.match(v)))):
            raise SchemaError(f"confidence must be a number: {str(d)[:120]}")

    def check_reason(d, kind):
        # plan_batch_schema marks `reason` required on every decision; enforce it here too so the
        # text-only providers (codex/claude/manual) match the SDK-enforced one and the human-facing
        # 'why' is never silently blank.
        if not str(d.get("reason", "")).strip():
            raise SchemaError(f"{kind}_decision requires a non-empty 'reason': {str(d)[:120]}")

    seen = set()
    for d in seg:
        if not isinstance(d, dict) or "segment_id" not in d or "proposed_action" not in d:
            raise SchemaError(f"segment_decision needs segment_id + proposed_action: {str(d)[:120]}")
        check_action(d["proposed_action"], S.SEGMENT_PROPOSED_ACTIONS, "segment")
        if not _id_like(d.get("segment_id")):
            raise SchemaError(f"segment_id must be an ID: '{d.get('segment_id')}'")
        for rid in d.get("referenced_ids", []) or []:     # counterpart take cited by a retake removal
            if not _id_like(rid):
                raise SchemaError(f"segment referenced_ids must be IDs, not timestamps: '{rid}'")
        check_review(d)
        check_reason(d, "segment")
        check_num(d)
        seen.add(str(d["segment_id"]).split("/")[-1])
    for d in obj.get("span_decisions", []) or []:
        if not isinstance(d, dict) or "proposed_action" not in d:
            raise SchemaError(f"span_decision needs proposed_action: {str(d)[:120]}")
        check_action(d["proposed_action"], S.SPAN_PROPOSED_ACTIONS, "span")
        sid, wids = d.get("span_id"), d.get("word_ids") or []
        if sid not in (None, "") and not _id_like(sid):
            raise SchemaError(f"span_id must be an ID, not a timestamp/number: '{sid}'")
        for w in wids:
            if not _id_like(w):
                raise SchemaError(f"word_ids must be IDs, not timestamps: '{w}'")
        for rid in d.get("referenced_ids", []) or []:    # counterpart take cited by a retake cut
            if not _id_like(rid):
                raise SchemaError(f"span referenced_ids must be IDs, not timestamps: '{rid}'")
        if not (_id_like(sid) or wids):
            raise SchemaError(f"span_decision must reference a span_id or word_ids: {str(d)[:120]}")
        check_review(d)
        check_reason(d, "span")
        check_num(d)
    for d in obj.get("gap_decisions", []) or []:
        if not isinstance(d, dict) or "gap_id" not in d or "proposed_action" not in d:
            raise SchemaError(f"gap_decision needs gap_id + proposed_action: {str(d)[:120]}")
        check_action(d["proposed_action"], S.GAP_PROPOSED_ACTIONS, "gap")
        if not _id_like(d.get("gap_id")):
            raise SchemaError(f"gap_id must be an ID: '{d.get('gap_id')}'")
        check_review(d)
        check_reason(d, "gap")
        check_num(d)
    for r in obj.get("review_regions", []) or []:
        # type-check before .get so a non-dict item (a bare string/list) raises SchemaError inside the
        # retry contract instead of an AttributeError that escapes it.
        if not isinstance(r, dict):
            raise SchemaError(f"review_region must be an object: {str(r)[:120]}")
        # the schema marks reason + linked_ids REQUIRED; enforce non-empty here so an empty region can't
        # round-trip to reason=''/linked_ids=[] and silently produce no Resolve marker at export.
        if not str(r.get("reason", "")).strip():
            raise SchemaError(f"review_region requires a non-empty 'reason': {str(r)[:120]}")
        lids = r.get("linked_ids", []) or []
        if not lids:
            raise SchemaError(f"review_region requires non-empty 'linked_ids': {str(r)[:120]}")
        for lid in lids:
            if not _id_like(lid):
                raise SchemaError(f"review_regions.linked_ids must be IDs: '{lid}'")
    missing = [i for i in expected_short_ids if i not in seen]
    if missing:
        raise SchemaError(f"no segment_decision returned for: {missing}")
    return obj


class LLMAdapter:
    """Base provider adapter: shared tracing, resume-from-cache, and the validate hook. Subclasses
    implement complete_json for their transport; all share the same validator and policy/evaluator."""
    name = "base"
    trace_dir = None   # set by decide.py to preserve exact prompts + raw responses
    # Default (and only) response validator: the plan-batch contract. Adapters call self.validate(...).
    validate = staticmethod(validate_plan_batch)

    def _trace(self, call_id, prompt, raw_text):
        """Persist the EXACT prompt sent and the RAW response (before validation/policy)."""
        if not self.trace_dir:
            return
        os.makedirs(self.trace_dir, exist_ok=True)
        open(os.path.join(self.trace_dir, f"{call_id}.prompt.txt"), "w", encoding="utf-8").write(prompt or "")
        open(os.path.join(self.trace_dir, f"{call_id}.response.json"), "w", encoding="utf-8").write(raw_text or "")

    # --- resume support -----------------------------------------------------------------
    # An interrupted batch run leaves the RAW responses of every FINISHED batch on disk (see
    # _trace). try_resume re-parses + re-validates one of those instead of re-calling the
    # provider, so a re-run continues from the last finished batch without re-spending quota.
    def _raw_cache_path(self, call_id):
        """Path of the saved raw response for call_id (override if the adapter names it differently)."""
        return os.path.join(self.trace_dir, f"{call_id}.response.json") if self.trace_dir else None

    def _parse_raw(self, raw):
        """Turn a saved raw response back into the JSON object to validate. Default: plain JSON.
        Adapters that wrap the reply in an envelope/fences override this with their own extractor."""
        return json.loads(raw)

    def try_resume(self, call_id, expected_short_ids):
        """Return the validated object for call_id from a prior run's saved raw response (NO provider
        call), or None if there is no usable cache (missing/empty/partial/superseded). Uses the SAME
        validator a fresh call would, so a resumed batch is indistinguishable from a freshly fetched one."""
        path = self._raw_cache_path(call_id)
        if not path or not os.path.exists(path):
            return None
        try:
            raw = open(path, encoding="utf-8").read()
        except OSError:
            return None
        if not raw.strip():
            return None
        try:
            return self.validate(self._parse_raw(raw), expected_short_ids)
        except Exception:
            return None   # partial/corrupt/superseded cache -> fall through to a fresh provider call

    def complete_json(self, call_id, system_text, user_text, schema, expected_short_ids):
        """Return a validated list[decision dict], or None if the result is pending (manual mode)."""
        raise NotImplementedError
