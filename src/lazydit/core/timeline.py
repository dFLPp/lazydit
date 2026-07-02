#!/usr/bin/env python3
"""
timeline.py — shared timeline geometry + pipeline-output context loading (LOW-LEVEL, layer = core).

The interval algebra (merge / subtract / overlap_len), the `load_ctx` loader that resolves IDs->time
from the prep artifacts (transcript / segments / gap candidates), and the span/action resolvers used to
turn a plan decision into a source-time interval. These primitives are shared by the decide, export, and
eval stages; they live in `core` so that export/render never have to import `decide` (which would invert
the dependency layering). `decide.plan` re-exports them, so existing `PL.merge` / `PL.load_ctx` /
`PL._span_interval` / `PL._proposed` call sites keep working unchanged.
"""
from __future__ import annotations

import json
import os

from lazydit.core import schemas as S

HERE = os.path.dirname(os.path.abspath(__file__))

# A decision's proposed action, tolerating the legacy 'action' key. Aliased here so the export stage
# resolves actions through one shared helper (the same ID->action math decide uses).
_proposed = S._plan_action


# ---- interval algebra ----------------------------------------------------------
def merge(iv):
    """Sort and union overlapping/touching intervals into a minimal disjoint list."""
    iv = sorted([list(x) for x in iv])
    out = []
    for s, e in iv:
        if out and s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def subtract(iv, a, b):
    """Remove the interval [a, b] from each interval in `iv`, splitting where needed."""
    out = []
    for s, e in iv:
        if b <= s or a >= e:
            out.append([s, e]); continue
        if a > s:
            out.append([s, a])
        if b < e:
            out.append([b, e])
    return [x for x in out if x[1] - x[0] > 1e-6]


def overlap_len(iv, a, b):
    """Total length of `iv` that falls inside [a, b]."""
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in iv)


# ---- cut-boundary snapping -------------------------------------------------------
# Whisper word timestamps are ±50-200ms and worst exactly at disfluencies/phrase edges — the places
# cuts land. VAD speech/silence edges are frame-accurate. Snapping a cut boundary to a nearby VAD
# edge stops cuts from clipping word onsets or leaving breath slivers in the kept audio.
SNAP_MAX_S = 0.15   # never move a boundary further than the plausible whisper timestamp error


def silence_edges(silence_intervals):
    """Flatten VAD silence intervals ([{'start','end'}, ...]) into a sorted list of speech/silence
    boundary times (each silence start = where speech actually ended; each end = where it resumes)."""
    iv = sorted([float(x["start"]), float(x["end"])] for x in silence_intervals)
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return sorted({t for s, e in merged for t in (s, e)})


def _nearest_edge(t, edges, max_shift):
    """The edge closest to t if it is within max_shift, else t unchanged. `edges` is sorted."""
    import bisect
    i = bisect.bisect_left(edges, t)
    best = t
    dist = max_shift + 1e-9
    for j in (i - 1, i):
        if 0 <= j < len(edges) and abs(edges[j] - t) < dist:
            best, dist = edges[j], abs(edges[j] - t)
    return best


def snap_to_edges(a, b, edges, max_shift=SNAP_MAX_S):
    """Snap both ends of the cut [a, b] to the nearest VAD speech edge within ±max_shift (trusting
    VAD geometry over whisper word timing). Returns the original interval when snapping would
    invert or collapse it."""
    if not edges:
        return a, b
    a2, b2 = _nearest_edge(a, edges, max_shift), _nearest_edge(b, edges, max_shift)
    if b2 - a2 > 1e-6:
        return a2, b2
    return a, b


# ---- context + plan IO ---------------------------------------------------------
def load_ctx(here=HERE):
    """Load the pipeline outputs (transcript, segments, inter-segment gap candidates) into one context
    dict, with word/gap lookup maps keyed by both full and short IDs so plan decisions referencing
    either form resolve to a timeline interval. (span_by_id starts empty; decide injects VAD-silence
    spans into it.)"""
    tr = json.load(open(os.path.join(here, "out/asr/transcript.json"), encoding="utf-8"))
    segs = json.load(open(os.path.join(here, "out/segment/segments.json"), encoding="utf-8"))["segments"]
    spans = []        # candidate spans/microspans came from the removed heuristic layer; none now
    gp = os.path.join(here, "out/signals/gap_candidates.json")
    gaps = json.load(open(gp, encoding="utf-8"))["gaps"] if os.path.exists(gp) else []
    micros = []
    # microspans are word-precise span candidates; expose them separately AND make them resolvable by
    # span_by_id so a future span_decision can reference a microspan id and the timeline can derive it.
    span_by_id = {sp["id"]: sp for sp in spans}
    span_by_id.update({m["id"]: m for m in micros})
    word_by_id = {w["id"]: w for w in tr["words"]}
    # The LLM echoes span IDs in SHORT form (micro0081, w0076) because the prompt prints them short.
    # Also key the span/word maps by the short id so span_id / word_ids resolve regardless of form —
    # otherwise a span_decision referencing "micro0081" misses the full-id key, _span_interval returns
    # None, and the LLM's trim is SILENTLY DROPPED from the timeline (the intra-segment-cut bug).
    span_by_id.update({k.split("/")[-1]: v for k, v in list(span_by_id.items())})
    word_by_id.update({k.split("/")[-1]: v for k, v in list(word_by_id.items())})
    # gaps too: key by BOTH full and short id (like spans/words above) so a gap_decision referencing
    # the SHORT id the prompt prints (e.g. "gap0001") still resolves — otherwise policy/derivation miss
    # it and a 'keep'/'remove' gap decision is SILENTLY DROPPED (the gap-id mismatch bug).
    gap_by_id = {g["id"]: g for g in gaps}
    gap_by_id.update({k.split("/")[-1]: v for k, v in list(gap_by_id.items())})
    return {
        "file_id": tr["file_id"], "window_end": tr["window_end"],
        "seg_by_short": {s["id"].split("/")[-1]: s for s in segs}, "segs": segs,
        "span_by_id": span_by_id, "spans": spans, "microspans": micros,
        "gap_by_id": gap_by_id, "gaps": gaps,
        "word_by_id": word_by_id, "words": tr["words"],
    }


def _span_interval(spd, ctx):
    """Resolve a SpanDecision to a (start, end) interval, preferring a candidate span_id, then an
    explicit word-ID range; None if unresolvable."""
    if spd.span_id and spd.span_id in ctx["span_by_id"]:
        sp = ctx["span_by_id"][spd.span_id]
        return sp["start"], sp["end"]
    ws = [ctx["word_by_id"][w] for w in spd.word_ids if w in ctx["word_by_id"]]
    if ws:
        return min(w["start"] for w in ws), max(w["end"] for w in ws)
    return None
