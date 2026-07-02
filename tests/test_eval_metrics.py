#!/usr/bin/env python3
"""
Standalone, offline test for lazydit.eval.metrics — synthetic data only (stdlib only).

Run:  .venv/bin/python tests/test_eval_metrics.py
Exits 0 and prints "PASS" on success; prints "FAIL ..." and exits 1 otherwise.
Not a pytest module on purpose (pytest is not a guaranteed dep); no fixtures, no I/O, no network.
"""
import os
import sys

# make the package importable when run as a plain script from the repo root or tests/.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit.eval import metrics as M  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


def approx(a, b, eps=1e-9):
    """True when floats a and b are within eps."""
    return abs(a - b) <= eps


# --- interval keep/remove precision/recall/f1 -----------------------------------

def test_interval_perfect_match():
    keep = [(0.0, 10.0), (20.0, 30.0)]
    r = M.keep_prf(keep, keep)
    check(approx(r["precision"], 1.0), f"perfect keep precision != 1.0 ({r})")
    check(approx(r["recall"], 1.0), f"perfect keep recall != 1.0 ({r})")
    check(approx(r["f1"], 1.0), f"perfect keep f1 != 1.0 ({r})")


def test_interval_half_overlap():
    ref = [(0.0, 10.0)]
    hyp = [(5.0, 15.0)]  # 5s overlap; hyp=10s, ref=10s
    r = M.keep_prf(ref, hyp)
    check(approx(r["precision"], 0.5), f"half-overlap precision ({r})")
    check(approx(r["recall"], 0.5), f"half-overlap recall ({r})")
    check(approx(r["f1"], 0.5), f"half-overlap f1 ({r})")


def test_interval_tolerance_recovers_offset():
    ref = [(0.0, 10.0)]
    hyp = [(0.3, 10.3)]  # off by 0.3s
    strict = M.keep_prf(ref, hyp, tolerance_s=0.0)
    tol = M.keep_prf(ref, hyp, tolerance_s=0.5)
    check(strict["f1"] < 1.0, f"strict f1 should be <1 for offset ({strict})")
    check(approx(tol["precision"], 1.0), f"tolerance precision should recover ({tol})")
    check(approx(tol["recall"], 1.0), f"tolerance recall should recover ({tol})")


def test_remove_prf_alias():
    rem = [(2.0, 4.0)]
    r = M.remove_prf(rem, rem)
    check(approx(r["f1"], 1.0), f"perfect remove f1 != 1.0 ({r})")


def test_empty_sets():
    r = M.keep_prf([], [])
    check(approx(r["f1"], 1.0), f"empty/empty f1 should be 1.0 ({r})")
    r2 = M.keep_prf([(0.0, 1.0)], [])
    check(approx(r2["recall"], 0.0), f"ref-only recall should be 0.0 ({r2})")


# --- boundary prf with collar ---------------------------------------------------

def test_boundary_perfect():
    b = [1.0, 5.0, 9.0]
    r = M.boundary_prf(b, b, tolerance_s=0.5)
    check(approx(r["f1"], 1.0), f"perfect boundary f1 != 1.0 ({r})")
    check(r["tp"] == 3 and r["fp"] == 0 and r["fn"] == 0, f"perfect boundary counts ({r})")


def test_boundary_off_by_one_within_tol():
    ref = [1.0, 5.0, 9.0]
    hyp = [1.2, 5.0, 9.0]  # first off by 0.2s, within 0.5 collar
    r = M.boundary_prf(ref, hyp, tolerance_s=0.5)
    check(r["tp"] == 3, f"off-by-one within tol should be a hit ({r})")
    check(approx(r["f1"], 1.0), f"off-by-one within tol f1 != 1.0 ({r})")


def test_boundary_off_outside_tol():
    ref = [1.0, 5.0, 9.0]
    hyp = [3.0, 5.0, 9.0]  # 3.0 is >0.5 from any ref -> fp; ref 1.0 unmatched -> fn
    r = M.boundary_prf(ref, hyp, tolerance_s=0.5)
    check(r["tp"] == 2 and r["fp"] == 1 and r["fn"] == 1, f"outside-tol counts ({r})")


def test_boundary_no_double_count():
    ref = [5.0]
    hyp = [5.0, 5.1]  # two hyp near one ref -> only one TP, one FP
    r = M.boundary_prf(ref, hyp, tolerance_s=0.5)
    check(r["tp"] == 1 and r["fp"] == 1, f"should not double-count near one ref ({r})")


# --- windowdiff & pk ------------------------------------------------------------

def test_windowdiff_identical_zero():
    seg = [0, 0, 1, 0, 0, 1, 0, 0]
    check(approx(M.windowdiff(seg, seg, 3), 0.0), "windowdiff identical != 0")
    check(approx(M.windowdiff("00100100", "00100100", 2), 0.0), "windowdiff str identical != 0")


def test_pk_identical_zero():
    seg = [0, 0, 1, 0, 0, 1, 0, 0]
    check(approx(M.pk(seg, seg, 3), 0.0), "pk identical != 0")


def test_windowdiff_pk_disagreement_positive():
    ref = [0, 0, 1, 0, 0, 0, 0, 0]
    hyp = [0, 0, 0, 0, 0, 1, 0, 0]  # boundary moved
    wd = M.windowdiff(ref, hyp, 3)
    p = M.pk(ref, hyp, 3)
    check(wd > 0.0, f"windowdiff should be >0 for moved boundary ({wd})")
    check(p > 0.0, f"pk should be >0 for moved boundary ({p})")


def test_segmentation_validation():
    try:
        M.windowdiff([0, 1], [0, 1, 0], 1)
        check(False, "windowdiff should raise on length mismatch")
    except ValueError:
        pass
    try:
        M.pk([0, 1, 0], [0, 1, 0], 0)
        check(False, "pk should raise on k<=0")
    except ValueError:
        pass


# --- error rate -----------------------------------------------------------------

def test_error_rate_perfect():
    cuts = [(1.0, 2.0), (5.0, 6.0)]
    r = M.error_rate(cuts, cuts)
    check(approx(r["error_rate"], 0.0), f"perfect ER != 0 ({r})")
    check(r["correct"] == 2 and r["deletions"] == 0 and r["insertions"] == 0, f"perfect ER decomp ({r})")


def test_error_rate_one_miss_one_fa():
    ref = [(1.0, 2.0), (5.0, 6.0)]            # N = 2
    hyp = [(1.0, 2.0), (9.0, 10.0)]           # 1 correct, 1 deletion (5-6), 1 insertion (9-10)
    r = M.error_rate(ref, hyp)
    check(r["correct"] == 1, f"ER correct ({r})")
    check(r["deletions"] == 1, f"ER deletions ({r})")
    check(r["insertions"] == 1, f"ER insertions ({r})")
    check(approx(r["error_rate"], (0 + 1 + 1) / 2), f"ER value ({r})")


def test_error_rate_empty_ref():
    r = M.error_rate([], [(1.0, 2.0)])  # N=0, one false alarm
    check(approx(r["error_rate"], 1.0), f"empty-ref ER should equal insertions ({r})")
    r2 = M.error_rate([], [])
    check(approx(r2["error_rate"], 0.0), f"empty/empty ER should be 0 ({r2})")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    if _FAILURES:
        for f in _FAILURES:
            print("FAIL:", f)
        print(f"FAIL ({len(_FAILURES)}/{len(tests)} checks failed)")
        sys.exit(1)
    print(f"PASS ({len(tests)} tests)")
    sys.exit(0)


if __name__ == "__main__":
    main()
