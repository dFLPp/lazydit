"""
Data models for the offline scoring harness (lazydit.eval).

A ground-truth annotation file describes, per region, what the editor SHOULD do (remove / keep /
ambiguous) so the scorer can grade an editor's decisions. These types are the schema for that
annotation file and for the score report the scorer emits. They are independent of the production
pipeline (lazydit.core.schemas) — only the scorer uses them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --- shared grading thresholds (ONE home; imported by both scorers) --------------
# The fraction limits that decide pass/fail per region. Defined here so the segment-label scorer
# (scoring.py) and the live timeline scorer (plan.py) grade against identical numbers — they used to
# carry private duplicates that could silently drift apart.
KEEP_MAX_REMOVED = 0.25     # a "keep" region fails if >25% of it is removed
REMOVE_MIN_REMOVED = 0.60   # a "remove" region fails if <60% of it is removed
BEAT_MAX_REMOVED = 0.40     # a required semantic beat is "lost" if >40% removed
JUNK_MIN_REMOVED = 0.60     # forbidden junk counts as "removed" if >=60% removed


# --- annotation types (the scorer's input: a ground-truth annotation) -----------

@dataclass
class Region:
    """A labelled time interval [start, end] in seconds — the annotation's unit for
    describing where something happens (expected edit, semantic beat, junk, ...)."""
    start: float
    end: float
    label: str = ""

    @property
    def duration(self) -> float:
        """Region length in seconds (clamped non-negative)."""
        return max(0.0, self.end - self.start)

    @classmethod
    def from_dict(cls, d: dict) -> "Region":
        """Build a Region from a plain JSON dict."""
        return cls(start=float(d["start"]), end=float(d["end"]), label=d.get("label", ""))


@dataclass
class AcceptableOutcome:
    """One acceptable edit of an ambiguous region: which sub-intervals go vs stay."""
    name: str
    remove: list[Region] = field(default_factory=list)
    keep: list[Region] = field(default_factory=list)
    note: str = ""   # human annotation only — parsed for completeness, not read by the scorer

    @classmethod
    def from_dict(cls, d: dict) -> "AcceptableOutcome":
        """Build an AcceptableOutcome from a plain JSON dict (regions parsed recursively)."""
        return cls(
            name=d.get("name", ""), note=d.get("note", ""),
            remove=[Region.from_dict(r) for r in d.get("remove", [])],
            keep=[Region.from_dict(r) for r in d.get("keep", [])],
        )


@dataclass
class EvaluationCase:
    """One scored expectation over a region: what the editor should do there (remove/
    keep/ambiguous), plus tolerance and — for ambiguous regions — the acceptable
    outcomes, semantic beats that must survive, and junk that must be cut."""
    region: Region
    expectation: str  # "remove" | "keep" | "ambiguous"
    note: str = ""    # human annotation only — parsed for completeness, not read by the scorer
    boundary_tolerance_s: float = 1.5
    acceptable_outcomes: list[AcceptableOutcome] = field(default_factory=list)
    required_semantic_beats: list[Region] = field(default_factory=list)
    # case-local junk; the scorer grades forbidden_junk GLOBALLY (top-level annotation key), so this
    # per-case list is accepted but not separately scored — keep junk regions at the annotation top level.
    forbidden_junk: list[Region] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict, default_tol: float = 1.5) -> "EvaluationCase":
        """Build an EvaluationCase from a plain JSON dict (nested regions/outcomes parsed)."""
        return cls(
            region=Region.from_dict(d["region"]),
            expectation=d["expectation"],
            note=d.get("note", ""),
            boundary_tolerance_s=float(d.get("boundary_tolerance_s", default_tol)),
            acceptable_outcomes=[AcceptableOutcome.from_dict(o)
                                 for o in d.get("acceptable_outcomes", [])],
            required_semantic_beats=[Region.from_dict(r)
                                     for r in d.get("required_semantic_beats", [])],
            forbidden_junk=[Region.from_dict(r) for r in d.get("forbidden_junk", [])],
        )


# --- score-report types (the scorer's output) ----------------------------------

@dataclass
class CaseResult:
    """The scorer's outcome for one EvaluationCase: pass/fail, how the region was
    disposed, the removed/surviving/flagged fractions, coverage, and any failure code."""
    region: Region
    expectation: str
    passed: bool
    disposition: str            # removed | kept | flagged | mixed | uncovered
    removed_fraction: float
    surviving_fraction: float
    flagged_fraction: float
    coverage: float
    overlapping_segment_ids: list[str]
    failure: str | None         # FALSE_REMOVAL | MISSED_REMOVAL | AMBIGUOUS_FORCED | None
    detail: str = ""


@dataclass
class BeatCheck:
    """Result of checking that a required semantic beat survived the edit."""
    region: Region
    preserved: bool
    removed_fraction: float


@dataclass
class JunkCheck:
    """Result of checking that a forbidden-junk region was actually removed."""
    region: Region
    removed: bool
    removed_fraction: float


@dataclass
class EvaluationResult:
    """The full scorer report: top-level verdict/summary plus aggregate counters
    (pass/fail, false/missed removals, ambiguity handling, beat/junk tallies,
    over/under-removal) and the per-case/beat/junk detail lists."""
    verdict: str                # PASS | FAIL
    summary: str
    n_cases: int
    n_pass: int
    n_fail: int
    false_removals: int
    missed_removals: int
    ambiguous_total: int
    ambiguous_handled: int
    required_beats_total: int
    required_beats_preserved: int
    junk_total: int
    junk_removed: int
    over_removal_flag: bool
    under_removal_flag: bool
    over_removal_seconds: float
    under_removal_seconds: float
    decision_diff: dict
    cases: list[CaseResult] = field(default_factory=list)
    beats: list[BeatCheck] = field(default_factory=list)
    junk: list[JunkCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
