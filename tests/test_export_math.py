#!/usr/bin/env python3
"""
Standalone, offline test for the EXPORT frame/marker math (stdlib only):
  * timecode: frame_of / fcp_time / tc_ndf / wsl_to_file_url
  * sections: resolve_ids_to_interval (1-2 ids = no outlier filter; >=3 drops a far stray),
              severity_of, make_remap (gap snap)
  * fcpxml.write_fcpxml: a zero-frame (sub-frame) interval is dropped and a marker pins to the right clip

Run:  .venv/bin/python tests/test_export_math.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit.export import sections as SEC  # noqa: E402
from lazydit.export import timecode as TC  # noqa: E402
from lazydit.export.fcpxml import write_fcpxml  # noqa: E402
from lazydit import render as R  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


# --- timecode -------------------------------------------------------------------

def test_timecode():
    check(TC.frame_of(1.0, 30, 1) == 30, "frame_of(1s@30) != 30")
    check(TC.frame_of(0.5, 30, 1) == 15, "frame_of(0.5s@30) != 15")
    check(TC.frame_of(1.0, 30000, 1001) == 30, "frame_of(1s@29.97) != 30")
    check(TC.fcp_time(90, 30, 1) == "90/30s", "fcp_time(90@30) wrong")
    check(TC.fcp_time(1, 30000, 1001) == "1001/30000s", "fcp_time(1@29.97) wrong")
    check(TC.tc_ndf(0, 30) == "00:00:00:00", "tc_ndf(0) wrong")
    check(TC.tc_ndf(91, 30) == "00:00:03:01", "tc_ndf(91@30) wrong")
    check(TC.tc_ndf(30 * 3661 + 7, 30) == "01:01:01:07", "tc_ndf(1h1m1s7f) wrong")
    check(TC.wsl_to_file_url("/mnt/c/Users/x/v.mkv") == "file://localhost/C:/Users/x/v.mkv",
          "wsl_to_file_url /mnt mapping wrong")
    check(TC.wsl_to_file_url("/home/x/v.mkv").startswith("file://"), "wsl_to_file_url non-/mnt prefix")


# --- sections geometry ----------------------------------------------------------

def _ctx():
    seg = {"seg0001": {"id": "f/seg0001", "start": 10.0, "end": 20.0},
           "seg0002": {"id": "f/seg0002", "start": 25.0, "end": 30.0},
           "seg9999": {"id": "f/seg9999", "start": 5000.0, "end": 5005.0}}
    return {"seg_by_short": seg, "span_by_id": {}, "gap_by_id": {}, "word_by_id": {}}


def test_resolve_ids_to_interval():
    ctx = _ctx()
    check(SEC.resolve_ids_to_interval(["seg0001"], ctx, {}) == (10.0, 20.0), "single id interval wrong")
    # 1-2 ids must NOT outlier-filter (else a 2-id region loses its earlier half)
    check(SEC.resolve_ids_to_interval(["seg0001", "seg0002"], ctx, {}) == (10.0, 30.0),
          "two-id span should be (10,30) with no outlier filtering")
    # >=3 ids: the far stray (5000s) is dropped; the local cluster survives
    iv = SEC.resolve_ids_to_interval(["seg0001", "seg0002", "seg9999"], ctx, {})
    check(iv == (10.0, 30.0), f"outlier not dropped from a 3-id region: {iv}")
    check(SEC.resolve_ids_to_interval(["nope"], ctx, {}) is None, "unresolvable ids should give None")


def test_severity_of():
    check(SEC.severity_of({"linked_ids": ["seg0001"]}, {"seg0001": "remove"}) == "cut?", "remove != cut?")
    check(SEC.severity_of({"linked_ids": ["seg0001"]}, {"seg0001": "trim"}) == "trim", "trim != trim")
    check(SEC.severity_of({"linked_ids": ["seg0001"]}, {"seg0001": "keep"}) == "review", "keep != review")


def test_make_remap():
    remap, total = SEC.make_remap([{"start": 0.0, "end": 10.0}, {"start": 20.0, "end": 30.0}])
    check(abs(total - 20.0) < 1e-9, "make_remap total wrong")
    check(abs(remap(5.0) - 5.0) < 1e-9, "remap inside first clip wrong")
    check(abs(remap(15.0) - 10.0) < 1e-9, "remap in a removed gap should snap to next clip start")
    check(abs(remap(25.0) - 15.0) < 1e-9, "remap inside second clip wrong")


def test_load_keep_intervals_preserves_empty_requested_timeline():
    plan = {"auto_keep_intervals": [{"start": 1.0, "end": 2.0}], "proposed_keep_intervals": []}
    got = SEC.load_keep_intervals(plan, os.path.join(tempfile.gettempdir(), "missing-plan.json"), "proposed")
    check(got == [], f"empty requested proposed timeline should not fall back to auto: {got}")


def test_fold_intervals_keep_restores_proposed_cut():
    sections = {
        "kept_intervals": [{"start": 10.0, "end": 20.0}],
        "sections": [{"id": "rr0", "source_start": 0.0, "source_end": 5.0}],
    }
    kept = R.fold_intervals(sections, {"flags": {"rr0": {"decision": "keep"}},
                                      "edits": {"cut": [], "restore": []}})
    check(kept == [{"start": 0.0, "end": 5.0}, {"start": 10.0, "end": 20.0}],
          f"Keep should restore a proposed-cut flag range: {kept}")


def test_render_concat_list_uses_relative_clip_paths():
    root = tempfile.mkdtemp(prefix="lazydit quote '")
    out_dir = os.path.join(root, "out", "export")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sections.json"), "w", encoding="utf-8") as f:
        import json
        json.dump({
            "source": "/tmp/source with ' quote.mp4",
            "fps": [30, 1],
            "kept_intervals": [{"start": 0.0, "end": 1.0}],
            "sections": [],
        }, f)
    old_run, old__run = R.subprocess.run, R._run
    try:
        R.subprocess.run = lambda *a, **k: None
        R._run = lambda cmd, emit: 0
        R.render(root, emit=lambda _line: None)
    finally:
        R.subprocess.run, R._run = old_run, old__run
    txt = open(os.path.join(out_dir, "_final_concat.txt"), encoding="utf-8").read()
    check(txt == "file '_segs/clip_0000.mp4'\n", f"concat list should not embed workspace path: {txt!r}")


# --- write_fcpxml: zero-frame drop + marker placement ---------------------------

def test_write_fcpxml_zero_frame_and_marker():
    intervals = [{"start": 0.0, "end": 0.0},      # zero-frame -> must be dropped
                 {"start": 0.0, "end": 1.0},
                 {"start": 2.0, "end": 3.0}]
    sections = [{"source_start": 0.5, "severity": "cut?", "reason": "flagged blip"}]
    path = os.path.join(tempfile.mkdtemp(prefix="lazydit_fcp_"), "export.fcpxml")
    write_fcpxml(path, "/mnt/c/v.mkv", intervals, sections, 30, 1, 10.0)
    xml = open(path, encoding="utf-8").read()
    n_clips = xml.count("<asset-clip")
    check(n_clips == 2, f"zero-frame interval not dropped (expected 2 clips, got {n_clips})")
    check(xml.count("<marker ") == 1, "expected exactly one marker")
    check("flagged blip" in xml, "marker note missing from FCPXML")


def main():
    test_timecode()
    test_resolve_ids_to_interval()
    test_severity_of()
    test_make_remap()
    test_load_keep_intervals_preserves_empty_requested_timeline()
    test_fold_intervals_keep_restores_proposed_cut()
    test_render_concat_list_uses_relative_clip_paths()
    test_write_fcpxml_zero_frame_and_marker()
    if _FAILURES:
        print("FAIL")
        for m in _FAILURES:
            print(f"  - {m}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
