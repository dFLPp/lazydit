#!/usr/bin/env python3
"""boundary_metrics.py — boundary detection (collar) + segmentation (WindowDiff, Pk) metrics.

Pure, dependency-free functions over boundary-time lists / 0-1 boundary sequences. The interval/detection
metrics and the shared ``_f1`` live in `interval_metrics`; `metrics` re-exports both as one library."""
from __future__ import annotations

from lazydit.eval.interval_metrics import _f1


# --- boundary precision / recall / F1 (mir_eval-style collar) -------------------

def boundary_prf(ref_boundaries, hyp_boundaries, tolerance_s: float = 0.5) -> dict:
    """Collar-windowed boundary precision/recall/F1 (mir_eval / segment-boundary style).

    ``ref_boundaries`` / ``hyp_boundaries`` are lists of boundary times in seconds. A hypothesised
    boundary is a true positive if it lies within ``tolerance_s`` of a reference boundary; matching
    is one-to-one (greedy nearest, each reference and each hypothesis used at most once) so
    duplicate hypotheses near one reference are not all rewarded.

    Returns ``{"precision","recall","f1","tp","fp","fn"}``.
    """
    ref = sorted(float(b) for b in ref_boundaries)
    hyp = sorted(float(b) for b in hyp_boundaries)
    # build all candidate matches within tolerance, then greedily take the closest pairs.
    candidates = []
    for hi, h in enumerate(hyp):
        for ri, r in enumerate(ref):
            d = abs(h - r)
            if d <= tolerance_s:
                candidates.append((d, hi, ri))
    candidates.sort()
    used_h, used_r = set(), set()
    tp = 0
    for _, hi, ri in candidates:
        if hi in used_h or ri in used_r:
            continue
        used_h.add(hi)
        used_r.add(ri)
        tp += 1
    fp = len(hyp) - tp
    fn = len(ref) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(ref) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(hyp) == 0 else 0.0)
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall),
            "tp": tp, "fp": fp, "fn": fn}


# --- segmentation metrics: WindowDiff & Pk --------------------------------------

def _as_mass(seg) -> list:
    """Coerce a segmentation into a 0/1 boundary-mass list (1 = boundary after this unit).

    Accepts either a 0/1 sequence (already boundary masses) or a string of '0'/'1' chars.
    """
    if isinstance(seg, str):
        return [1 if ch == "1" else 0 for ch in seg]
    return [1 if int(x) else 0 for x in seg]


def _boundaries_in_window(mass, i, k) -> int:
    """Number of boundaries in the half-open window of k units starting at position i."""
    return sum(mass[i:i + k])


def windowdiff(ref_seg, hyp_seg, k: int) -> float:
    """WindowDiff (Pevzner & Hearst, 2002) over two equal-length 0/1 boundary sequences.

    Slides a window of width ``k`` units across both segmentations and counts the fraction of
    window positions where the number of reference boundaries differs from the number of
    hypothesis boundaries. 0.0 = identical segmentation; higher = worse. ``k`` is typically half
    the mean reference segment length.

    Returns a float in [0, 1]. Raises ValueError on length mismatch or non-positive k.
    """
    ref = _as_mass(ref_seg)
    hyp = _as_mass(hyp_seg)
    if len(ref) != len(hyp):
        raise ValueError("ref_seg and hyp_seg must have equal length")
    if k <= 0:
        raise ValueError("k must be a positive integer")
    n = len(ref)
    # We evaluate n-k+1 windows (the range(positions+1) below), i.e. every window of width k that
    # fits. Some references normalize by n-k instead; this implementation deliberately uses n-k+1.
    positions = n - k  # window START positions; window count = positions + 1 = n - k + 1
    if positions <= 0:
        return 0.0
    errors = 0
    for i in range(positions + 1):
        rb = _boundaries_in_window(ref, i, k)
        hb = _boundaries_in_window(hyp, i, k)
        if rb != hb:
            errors += 1
    return errors / (positions + 1)


def pk(ref_seg, hyp_seg, k: int) -> float:
    """Pk metric (Beeferman et al., 1999) over two equal-length 0/1 boundary sequences.

    Slides a probe of length ``k`` and asks, for each position, whether the two endpoints fall in
    the same segment; counts the fraction of positions where reference and hypothesis disagree on
    that same-segment question. 0.0 = identical segmentation; higher = worse.

    Returns a float in [0, 1]. Raises ValueError on length mismatch or non-positive k.
    """
    ref = _as_mass(ref_seg)
    hyp = _as_mass(hyp_seg)
    if len(ref) != len(hyp):
        raise ValueError("ref_seg and hyp_seg must have equal length")
    if k <= 0:
        raise ValueError("k must be a positive integer")
    n = len(ref)
    # prefix sums of boundary masses to test "are i and i+k in the same segment?"
    ref_pre = [0]
    hyp_pre = [0]
    for x in ref:
        ref_pre.append(ref_pre[-1] + x)
    for x in hyp:
        hyp_pre.append(hyp_pre[-1] + x)
    # n-k+1 probe positions (see windowdiff for the n-k+1 vs n-k convention note; pinned by tests).
    positions = n - k
    if positions <= 0:
        return 0.0
    errors = 0
    for i in range(positions + 1):
        # a boundary lies strictly between unit i and unit i+k iff the mass over [i, i+k) > 0
        ref_diff = (ref_pre[i + k] - ref_pre[i]) > 0
        hyp_diff = (hyp_pre[i + k] - hyp_pre[i]) > 0
        if ref_diff != hyp_diff:
            errors += 1
    return errors / (positions + 1)
