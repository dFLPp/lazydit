#!/usr/bin/env python3
"""interval_metrics.py — keep/remove (interval) precision/recall/F1 + detection error rate.

Part of the offline scoring YARDSTICK: pure, dependency-free functions over lists of [start, end] second
intervals. No file/network/pipeline imports. Boundary & segmentation metrics live in `boundary_metrics`;
`metrics` re-exports both as one library."""
from __future__ import annotations

from typing import Sequence

Interval = Sequence[float]  # (start, end) in seconds


# --- interval helpers -----------------------------------------------------------

def _norm(intervals):
    """Return intervals as a sorted list of [start, end] floats with start<=end, dropping empties."""
    out = []
    for iv in intervals:
        a, b = float(iv[0]), float(iv[1])
        if b < a:
            a, b = b, a
        if b > a:
            out.append([a, b])
    out.sort()
    return out


def _merge(intervals):
    """Merge overlapping/adjacent intervals into a disjoint sorted list (input need not be sorted)."""
    norm = _norm(intervals)
    if not norm:
        return []
    merged = [norm[0][:]]
    for a, b in norm[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _total_len(intervals):
    """Total covered duration (seconds) of a set of intervals, counting overlaps once."""
    return sum(b - a for a, b in _merge(intervals))


def _intersection_len(xs, ys):
    """Total duration (seconds) of the overlap between two interval sets (each merged first)."""
    a = _merge(xs)
    b = _merge(ys)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _f1(precision, recall):
    """Harmonic mean of precision and recall (0.0 when both are 0)."""
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


# --- interval (keep / remove) precision / recall / F1 ---------------------------

def interval_prf(ref_keep, hyp_keep, tolerance_s: float = 0.0) -> dict:
    """Overlap-based precision/recall/F1 of a hypothesised keep-set vs a reference keep-set.

    Both arguments are lists of ``(start, end)`` intervals in seconds describing what is KEPT.
    Precision = (kept duration that should have been kept) / (total kept duration in hyp).
    Recall    = (kept duration that should have been kept) / (total kept duration in ref).
    ``tolerance_s`` dilates the reference by that many seconds per side before overlap, so a
    keep that is off by less than the tolerance still counts as correct.

    Returns ``{"precision","recall","f1","intersection_s","ref_s","hyp_s"}``.
    """
    ref = _merge(ref_keep)
    hyp = _merge(hyp_keep)
    if tolerance_s > 0.0:
        ref_dil = _merge([[a - tolerance_s, b + tolerance_s] for a, b in ref])
    else:
        ref_dil = ref
    inter = _intersection_len(hyp, ref_dil)
    hyp_s = _total_len(hyp)
    ref_s = _total_len(ref)
    precision = inter / hyp_s if hyp_s > 0 else (1.0 if ref_s == 0 else 0.0)
    # recall counts reference duration matched by hyp (within tolerance) over the (un-dilated)
    # reference duration, capped at 1.0 so dilation can only forgive an offset, never inflate.
    recall = min(1.0, inter / ref_s) if ref_s > 0 else (1.0 if hyp_s == 0 else 0.0)
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall),
            "intersection_s": inter, "ref_s": ref_s, "hyp_s": hyp_s}


def keep_prf(ref_keep, hyp_keep, tolerance_s: float = 0.0) -> dict:
    """Interval precision/recall/F1 over the KEPT timeline (alias of interval_prf)."""
    return interval_prf(ref_keep, hyp_keep, tolerance_s)


def remove_prf(ref_remove, hyp_remove, tolerance_s: float = 0.0) -> dict:
    """Interval precision/recall/F1 over the REMOVED timeline.

    Same overlap math as keep_prf but applied to the cut (removed) intervals — useful when the
    quantity of interest is what was deleted rather than what survived.
    """
    return interval_prf(ref_remove, hyp_remove, tolerance_s)


# --- detection error rate (sed_eval-style) --------------------------------------

def error_rate(ref, hyp, tolerance_s: float = 0.0) -> dict:
    """sed_eval-style error rate ER = (S + D + I) / N over detected cut regions.

    ``ref`` / ``hyp`` are lists of ``(start, end)`` cut (removed) regions in seconds. Reference
    and hypothesis regions are matched one-to-one by temporal overlap (greedy, largest overlap
    first; ``tolerance_s`` dilates each reference region per side before matching). From the
    matching:

    * Correct (C)        = matched pairs.
    * Substitutions (S)  = 0 here (single class) — kept for the decomposition's shape.
    * Deletions (D)      = reference regions with no matched hypothesis (misses).
    * Insertions (I)     = hypothesis regions with no matched reference (false alarms).
    * N                  = number of reference regions.

    ``ER = (S + D + I) / N`` (with N==0: ER is 0.0 if hyp is also empty, else equals I).

    Returns ``{"error_rate","substitutions","deletions","insertions","correct","n_ref","n_hyp"}``.
    """
    refs = _norm(ref)
    hyps = _norm(hyp)
    if tolerance_s > 0.0:
        refs_match = [[a - tolerance_s, b + tolerance_s] for a, b in refs]
    else:
        refs_match = refs

    # candidate overlaps between each ref and each hyp; greedily match largest overlap first.
    candidates = []
    for ri, (ra, rb) in enumerate(refs_match):
        for hi, (ha, hb) in enumerate(hyps):
            ov = min(rb, hb) - max(ra, ha)
            if ov > 0:
                candidates.append((ov, ri, hi))
    candidates.sort(reverse=True)
    used_r, used_h = set(), set()
    correct = 0
    for _, ri, hi in candidates:
        if ri in used_r or hi in used_h:
            continue
        used_r.add(ri)
        used_h.add(hi)
        correct += 1

    n_ref = len(refs)
    n_hyp = len(hyps)
    substitutions = 0  # single detection class -> no label confusions possible
    deletions = n_ref - correct
    insertions = n_hyp - correct
    if n_ref > 0:
        er = (substitutions + deletions + insertions) / n_ref
    else:
        er = 0.0 if n_hyp == 0 else float(insertions)
    return {"error_rate": er, "substitutions": substitutions, "deletions": deletions,
            "insertions": insertions, "correct": correct, "n_ref": n_ref, "n_hyp": n_hyp}
