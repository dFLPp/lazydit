"""
Data models for the editorial video editor.

Pure standard library (dataclasses + json). No third-party deps, by design.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

# --- controlled vocabularies (plain tuples → trivial JSON, easy validation) -----

ACTIONS = (
    "keep", "remove", "trim_start", "trim_end", "trim_middle", "split",
    "needs_wider_context", "needs_human_review",
)
# Actions whose content substantially SURVIVES into the final cut:
SURVIVING_ACTIONS = ("keep", "trim_start", "trim_end", "trim_middle", "split")
# Actions that DEFER the call (no confident auto-edit) — the right answer for ambiguity:
FLAG_ACTIONS = ("needs_wider_context", "needs_human_review")

# --- pipeline types --------------------------------------------------------------

@dataclass
class Segment:
    """A transcript segment (sentence-ish span of beats) — the primary unit the
    editorial decision pipeline labels keep/remove."""
    id: str
    file_id: str
    start: float
    end: float
    text: str = ""
    beat_ids: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        """Segment length in seconds (clamped non-negative)."""
        return max(0.0, self.end - self.start)

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        """Build a Segment from a plain JSON dict, coercing/defaulting fields."""
        return cls(
            id=d["id"], file_id=d.get("file_id", ""),
            start=float(d["start"]), end=float(d["end"]),
            text=d.get("text", ""), beat_ids=list(d.get("beat_ids", [])),
        )


@dataclass
class EditorialDecision:
    """A per-segment editorial verdict (legacy segment-level schema): the chosen action
    plus category, reason, references, relationship links, and risk/safety flags."""
    segment_id: str
    action: str
    confidence: float
    category: str
    reason: str
    referenced_ids: list[str] = field(default_factory=list)
    # relationship_links: e.g. {"superseded_by", "amends", "continues", "depends_on": "..."}
    relationship_links: dict = field(default_factory=dict)
    risk_of_wrong_cut: str = "low"
    safe_to_auto_remove: bool = False
    trim_at_ids: list[str] = field(default_factory=list)

    def survives(self) -> bool:
        """True if this action keeps the segment's content (substantially) in the cut."""
        return self.action in SURVIVING_ACTIONS

    def is_removal(self) -> bool:
        """True if the segment is removed outright."""
        return self.action == "remove"

    def is_flag(self) -> bool:
        """True if the action defers the call (needs wider context / human review)."""
        return self.action in FLAG_ACTIONS

    @classmethod
    def from_dict(cls, d: dict) -> "EditorialDecision":
        """Build an EditorialDecision from a plain JSON dict, coercing/defaulting fields."""
        return cls(
            segment_id=d["segment_id"], action=d["action"],
            confidence=float(d.get("confidence", 0.0)), category=d.get("category", ""),
            reason=d.get("reason", ""), referenced_ids=list(d.get("referenced_ids", [])),
            relationship_links=dict(d.get("relationship_links", {})),
            risk_of_wrong_cut=d.get("risk_of_wrong_cut", "low"),
            safe_to_auto_remove=bool(d.get("safe_to_auto_remove", False)),
            trim_at_ids=list(d.get("trim_at_ids", [])),
        )


# --- EditorialPlan (review-semantics repair) ------------------------------------
# "What edit is proposed" is separated from "whether a human must approve it": the model emits a
# proposed_action + a review_required MODIFIER; policy then sets safe_to_auto_apply and TWO timelines
# are derived (decide/plan.py) — auto_keep_intervals (only safe cuts) vs proposed_keep_intervals (all).

SEGMENT_PROPOSED_ACTIONS = ("keep", "remove")
SPAN_PROPOSED_ACTIONS = ("keep", "remove", "trim")
GAP_PROPOSED_ACTIONS = ("keep", "remove")
# Actions that REMOVE material — ONE definition shared by policy.is_cut and plan._derive so they can
# never disagree on what counts as a cut (an action policy gates but derivation never enacts).
CUT_ACTIONS = ("remove", "trim")

_LEGACY_TRIM_ACTIONS = ("trim_start", "trim_end", "trim_middle")
_VALID_PLAN_ACTIONS = ("keep", "remove", "trim")


def _plan_action(d: dict) -> str:
    """A decision's proposed_action (tolerating the legacy 'action' key). Legacy trim_* collapse to
    'trim'; keep/remove/trim pass through; anything else — None, needs_*, the vestigial 'split', any
    unknown token — maps to 'keep' (review-first READ path: an unknown action is never read as a cut)."""
    a = d.get("proposed_action", d.get("action"))
    if a in _LEGACY_TRIM_ACTIONS:
        return "trim"
    return a if a in _VALID_PLAN_ACTIONS else "keep"


@dataclass
class SegmentDecision:
    """A plan-level decision on one whole segment: the proposed action plus the
    review_required modifier, confidence, and the policy-set safe_to_auto_apply flag."""
    segment_id: str
    proposed_action: str              # keep | remove  (NOT needs_human_review)
    review_required: bool = False     # modifier: must a human confirm this edit?
    review_reason: str = ""           # required when review_required is True
    confidence: float = 0.0
    safe_to_auto_apply: bool = False  # set by deterministic policy, never by the model
    category: str = ""
    reason: str = ""
    referenced_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "SegmentDecision":
        """Parse one segment decision from a plan-fragment/on-disk dict (tolerates legacy 'action')."""
        return cls(
            segment_id=d.get("segment_id", ""), proposed_action=_plan_action(d),
            review_required=bool(d.get("review_required", False)), review_reason=d.get("review_reason", ""),
            confidence=float(d.get("confidence", 0.0)), safe_to_auto_apply=bool(d.get("safe_to_auto_apply", False)),
            category=d.get("category", ""), reason=d.get("reason", ""),
            referenced_ids=list(d.get("referenced_ids", [])),
        )


@dataclass
class SpanDecision:
    """A plan-level decision on an intra-segment span (a candidate span_id OR an explicit
    word-ID range): the proposed action plus review modifier and confidence."""
    proposed_action: str              # keep | remove | trim
    span_id: str | None = None        # reference a candidate span, OR ...
    word_ids: list[str] = field(default_factory=list)   # ... an explicit word range (IDs only)
    review_required: bool = False
    review_reason: str = ""
    confidence: float = 0.0
    safe_to_auto_apply: bool = False
    reason: str = ""
    referenced_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "SpanDecision":
        """Parse one span decision from a plan-fragment/on-disk dict."""
        return cls(
            proposed_action=_plan_action(d), span_id=d.get("span_id") or None,
            word_ids=list(d.get("word_ids", [])), review_required=bool(d.get("review_required", False)),
            review_reason=d.get("review_reason", ""), confidence=float(d.get("confidence", 0.0)),
            safe_to_auto_apply=bool(d.get("safe_to_auto_apply", False)), reason=d.get("reason", ""),
            referenced_ids=list(d.get("referenced_ids", [])),
        )


@dataclass
class GapDecision:
    """A plan-level decision on an inter-segment gap (silence): keep/remove, plus review + confidence.
    No `referenced_ids`: a gap is dead air, not a retake (nothing to cite). The decide prompt tells the
    model NOT to emit gap_decisions (deterministic VAD geometry owns silence), but the schema/pipeline
    still accept them (resolved remove-dominant) so a manual provider or future policy can override one."""
    gap_id: str
    proposed_action: str              # keep | remove
    review_required: bool = False
    review_reason: str = ""
    confidence: float = 0.0
    safe_to_auto_apply: bool = False
    reason: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "GapDecision":
        """Parse one gap decision from a plan-fragment/on-disk dict."""
        return cls(
            gap_id=d.get("gap_id", ""), proposed_action=_plan_action(d),
            review_required=bool(d.get("review_required", False)), review_reason=d.get("review_reason", ""),
            confidence=float(d.get("confidence", 0.0)), safe_to_auto_apply=bool(d.get("safe_to_auto_apply", False)),
            reason=d.get("reason", ""),
        )


@dataclass
class ReviewRegion:
    """A region the editor flags for human review, optionally time-bounded and
    linked to the segment/span/gap/relation IDs that triggered it."""
    reason: str = ""
    start: float | None = None
    end: float | None = None
    linked_ids: list[str] = field(default_factory=list)   # segment/span/gap/relation IDs

    @classmethod
    def from_dict(cls, d: dict) -> "ReviewRegion":
        """Parse one review region from a plan-fragment/on-disk dict."""
        return cls(reason=d.get("reason", ""), start=d.get("start"), end=d.get("end"),
                   linked_ids=list(d.get("linked_ids", [])))


@dataclass
class KeepInterval:
    """A surviving interval of the derived timeline (what stays in the final cut),
    tagged with the source segment(s)/gap that produced it."""
    start: float
    end: float
    source: str = ""                  # which segment(s)/gap produced it (for inspection)

    @classmethod
    def from_dict(cls, d: dict) -> "KeepInterval":
        """Parse one keep-interval from an on-disk dict."""
        return cls(start=float(d["start"]), end=float(d["end"]), source=d.get("source", ""))


@dataclass
class EditorialPlan:
    """The full editorial plan for one file: segment/span/gap decisions and review
    regions, plus the two derived timelines (auto-applicable vs all-proposed cuts)."""
    file_id: str = ""
    provider: str = ""
    segment_decisions: list[SegmentDecision] = field(default_factory=list)
    span_decisions: list[SpanDecision] = field(default_factory=list)
    gap_decisions: list[GapDecision] = field(default_factory=list)
    review_regions: list[ReviewRegion] = field(default_factory=list)
    auto_keep_intervals: list[KeepInterval] = field(default_factory=list)
    proposed_keep_intervals: list[KeepInterval] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "EditorialPlan":
        """Parse a whole plan dict (a merged LLM result or an on-disk editorial_plan.json) into the
        typed model — the one place raw plan JSON becomes objects for policy/derivation to operate on."""
        return cls(
            file_id=d.get("file_id", ""), provider=d.get("provider", ""),
            segment_decisions=[SegmentDecision.from_dict(x) for x in d.get("segment_decisions", []) or []],
            span_decisions=[SpanDecision.from_dict(x) for x in d.get("span_decisions", []) or []],
            gap_decisions=[GapDecision.from_dict(x) for x in d.get("gap_decisions", []) or []],
            review_regions=[ReviewRegion.from_dict(x) for x in d.get("review_regions", []) or []],
            auto_keep_intervals=[KeepInterval.from_dict(x) for x in d.get("auto_keep_intervals", []) or []],
            proposed_keep_intervals=[KeepInterval.from_dict(x) for x in d.get("proposed_keep_intervals", []) or []],
        )

    def to_dict(self) -> dict:
        """Serialize back to the canonical plan JSON (the on-disk / studio / evaluator wire format)."""
        return asdict(self)


# --- LLM-facing plan JSON Schema ------------------------------------------------
# Generated from the dataclasses above so the wire contract the model must satisfy and the in-memory
# model live in ONE place. safe_to_auto_apply and the derived timelines are deterministic
# (policy/derivation), so they are NOT model-facing and are intentionally absent here.
_S_STR = {"type": "string"}
_S_NUM = {"type": "number"}
_S_BOOL = {"type": "boolean"}
_S_IDS = {"type": "array", "items": {"type": "string"}}


def _obj(props: dict, required: list[str]) -> dict:
    """A closed JSON-Schema object (no additional properties)."""
    return {"type": "object", "additionalProperties": False, "properties": props, "required": required}


def plan_batch_schema() -> dict:
    """JSON Schema for ONE plan fragment the LLM must emit (segment/span/gap/review decisions)."""
    seg = _obj({"segment_id": _S_STR,
                "proposed_action": {"type": "string", "enum": list(SEGMENT_PROPOSED_ACTIONS)},
                "review_required": _S_BOOL, "review_reason": _S_STR, "confidence": _S_NUM,
                "category": _S_STR, "reason": _S_STR, "referenced_ids": _S_IDS},
               ["segment_id", "proposed_action", "review_required", "reason"])
    span = _obj({"span_id": _S_STR, "word_ids": _S_IDS,
                 "proposed_action": {"type": "string", "enum": list(SPAN_PROPOSED_ACTIONS)},
                 "review_required": _S_BOOL, "review_reason": _S_STR, "confidence": _S_NUM,
                 "reason": _S_STR, "referenced_ids": _S_IDS},
                ["proposed_action", "review_required", "reason"])
    gap = _obj({"gap_id": _S_STR,
                "proposed_action": {"type": "string", "enum": list(GAP_PROPOSED_ACTIONS)},
                "review_required": _S_BOOL, "review_reason": _S_STR, "confidence": _S_NUM, "reason": _S_STR},
               ["gap_id", "proposed_action", "review_required", "reason"])
    review = _obj({"reason": _S_STR, "linked_ids": _S_IDS}, ["reason", "linked_ids"])
    return _obj({"segment_decisions": {"type": "array", "items": seg},
                 "span_decisions": {"type": "array", "items": span},
                 "gap_decisions": {"type": "array", "items": gap},
                 "review_regions": {"type": "array", "items": review}},
                ["segment_decisions"])


def chapter_assign_schema() -> dict:
    """JSON Schema for the chapter-assignment pass: one chapter label per requested segment id.
    Grouping into chapters is the model's SEMANTIC judgment (re-records of the same step share a
    label even when far apart in time); deterministic code turns these labels into segment sets."""
    assign = _obj({"segment_id": _S_STR, "chapter": _S_STR}, ["segment_id", "chapter"])
    return _obj({"assignments": {"type": "array", "items": assign}}, ["assignments"])
