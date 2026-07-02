#!/usr/bin/env python3
"""
Standalone, offline test (stdlib only) for the export/pipeline/adapter hardening:
  * pipeline._list_videos — natural sort (part1 < part2 < part10, not lexical)
  * ingest.resolve_window_end — the end<=0 "whole video" sentinel + clamp (pure; no ffmpeg)
  * pipeline.status — survives a torn sections.json (no 500 for status / the project picker)
  * eval.compare.compare_intervals — keep F1 = 1.0 on a perfect match, 0.0 when disjoint
  * codex/claude adapters — CODEX_ARGS/CLAUDE_CODE_ARGS parsed with shlex (quoted values survive)
  * adapters.base.validate_plan_batch — a non-dict review_regions item raises SchemaError

Run:  .venv/bin/python tests/test_export_pipeline_fixes.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit import pipeline as P  # noqa: E402
from lazydit.eval import compare as C  # noqa: E402
from lazydit.prep.ingest import resolve_window_end  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


# --- natural sort ---------------------------------------------------------------

def test_natural_sort():
    d = tempfile.mkdtemp(prefix="lazydit_vids_")
    for n in ("part10.mp4", "part2.mp4", "part1.mp4", "notes.txt"):
        open(os.path.join(d, n), "w").close()
    names = [os.path.basename(p) for p in P._list_videos(d)]
    check(names == ["part1.mp4", "part2.mp4", "part10.mp4"],
          f"natural sort should order part1<part2<part10 (got {names})")


# --- end<=0 sentinel ------------------------------------------------------------

def test_window_end_sentinel():
    check(resolve_window_end(0, 100.0) == 100.0, "end 0 -> whole video (probed duration)")
    check(resolve_window_end(-5, 100.0) == 100.0, "negative end -> whole video")
    check(resolve_window_end(50, 100.0) == 50.0, "normal end passes through unchanged")
    check(resolve_window_end(200, 100.0) == 100.0, "end past the source clamps to duration")
    check(resolve_window_end(0, None) == 1e9, "whole video + unknown duration -> open bound")
    check(resolve_window_end(50, None) == 50.0, "explicit end + unknown duration passes through")


# --- status survives a torn sections.json ---------------------------------------

def test_status_torn_sections():
    root = tempfile.mkdtemp(prefix="lazydit_status_")
    exp = os.path.join(root, "out", "export")
    os.makedirs(exp)
    open(os.path.join(exp, "sections.json"), "w", encoding="utf-8").write("{ not valid json ]")
    st = P.status(root)                              # must NOT raise
    check(st["exported"] is True, "a torn sections.json keeps exported True")
    check(st.get("n_flags") is None and st.get("n_clips") is None,
          "a torn sections.json reports n_flags/n_clips as None")


# --- compare.py metrics ---------------------------------------------------------

def test_compare_metrics():
    both = [[0.0, 10.0], [20.0, 30.0]]
    r = C.compare_intervals(both, list(both))
    check(abs(r["keep"]["f1"] - 1.0) < 1e-9, "identical keep sets -> keep F1 1.0")
    check(abs(r["ref_kept_s"] - 20.0) < 1e-9 and abs(r["hyp_kept_s"] - 20.0) < 1e-9,
          "identical keep sets -> 20s kept each side")
    check(abs(r["boundary_0.5s"]["f1"] - 1.0) < 1e-9, "identical boundaries -> boundary F1 1.0")

    r2 = C.compare_intervals([[0.0, 10.0]], [[20.0, 30.0]])
    check(r2["keep"]["f1"] == 0.0, "disjoint keep sets -> keep F1 0.0")
    check(abs(r2["ref_removed_s"] - 20.0) < 1e-9,
          "disjoint: reference removed [10,30] over the [0,30] span = 20s")


# --- adapter shlex parsing ------------------------------------------------------

def test_adapter_shlex_args():
    from lazydit.decide.adapters.codex_cli import CodexCLIAdapter
    from lazydit.decide.adapters.claude_code_cli import ClaudeCodeCLIAdapter

    saved_which = shutil.which
    saved_env = {k: os.environ.get(k) for k in
                 ("CODEX_ARGS", "CLAUDE_CODE_ARGS", "CLAUDE_CODE_MODEL", "CODEX_MODEL")}
    shutil.which = lambda *a, **k: "/usr/bin/stub"   # make both adapters resolve without a real binary
    try:
        os.environ["CODEX_ARGS"] = '--config foo="bar baz" --flag'
        cx = CodexCLIAdapter()
        check(cx.extra == ["--config", "foo=bar baz", "--flag"],
              f"CODEX_ARGS must be shlex-split, quotes preserved (got {cx.extra})")

        os.environ["CLAUDE_CODE_ARGS"] = '--permission-mode "bypass all"'
        os.environ["CLAUDE_CODE_MODEL"] = "opus"
        cc = ClaudeCodeCLIAdapter()
        check(cc.extra == ["--permission-mode", "bypass all"],
              f"CLAUDE_CODE_ARGS must be shlex-split, quotes preserved (got {cc.extra})")
        check(cc.model == "opus", "CLAUDE_CODE_MODEL should populate the adapter model")
    finally:
        shutil.which = saved_which
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --- validator rejects a non-dict review_region --------------------------------

def test_validate_rejects_nondict_region():
    from lazydit.decide.adapters.base import SchemaError, validate_plan_batch
    obj = {
        "segment_decisions": [{"segment_id": "f/seg1", "proposed_action": "keep",
                               "review_required": False, "reason": "ok"}],
        "review_regions": ["not-a-dict"],
    }
    try:
        validate_plan_batch(obj, ["seg1"])
        check(False, "a non-dict review_regions item must raise SchemaError")
    except SchemaError:
        check(True, "")
    except Exception as e:                           # any OTHER error escapes the retry contract
        check(False, f"non-dict review_region raised {type(e).__name__}, expected SchemaError")


def main():
    test_natural_sort()
    test_window_end_sentinel()
    test_status_torn_sections()
    test_compare_metrics()
    test_adapter_shlex_args()
    test_validate_rejects_nondict_region()
    if _FAILURES:
        print("FAIL")
        for m in _FAILURES:
            print(f"  - {m}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
