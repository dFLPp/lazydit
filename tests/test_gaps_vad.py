#!/usr/bin/env python3
"""
Standalone test for src/lazydit/prep/gaps.py.

Builds a synthetic workspace (window + segments + the shared out/asr/vad.json contract), runs the
real gaps.py stage, and asserts:

  * an inter-segment gap that VAD marks as silence  -> removable_default True
  * an inter-segment gap overlapping VAD speech      -> removable_default False
  * gap ids and the output schema are as expected
  * with vad.json ABSENT, gaps are still emitted (no crash) and default to NOT removable
    (graceful, review-first degradation when VAD is unavailable), deterministically

Run:  .venv/bin/python tests/test_gaps_vad.py
Stdlib only (+ subprocess to drive the real module). No pytest. No private data.
"""
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO, ".venv", "bin", "python")
if not os.path.exists(PY):
    PY = sys.executable

FILE_ID = "synthetic_clip"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def build_workspace(root, *, with_vad):
    """Lay out the minimal files gaps.py reads. Times are SOURCE seconds.

    Timeline (window 0..30):
      seg0  0.0 - 5.0
      seg1 10.0 - 15.0   -> GAP A: 5.0-10.0  (VAD: pure silence  -> removable)
      seg2 20.0 - 25.0   -> GAP B: 15.0-20.0 (VAD: speech inside -> NOT removable)
    """
    write_json(os.path.join(root, "out/asr/window.json"), {
        "file_id": FILE_ID, "window_start": 0.0, "window_end": 30.0,
    })
    write_json(os.path.join(root, "out/segment/segments.json"), {
        "segments": [
            {"id": f"{FILE_ID}/seg0", "start": 0.0, "end": 5.0},
            {"id": f"{FILE_ID}/seg1", "start": 10.0, "end": 15.0},
            {"id": f"{FILE_ID}/seg2", "start": 20.0, "end": 25.0},
        ]
    })
    if with_vad:
        write_json(os.path.join(root, "out/asr/vad.json"), {
            "file_id": FILE_ID, "sampling_rate": 16000, "window_start": 0.0,
            "speech_intervals": [
                {"start": 0.0, "end": 5.0},
                {"start": 16.0, "end": 19.0},   # lands inside GAP B
                {"start": 20.0, "end": 25.0},
            ],
            "silence_intervals": [
                {"start": 5.0, "end": 10.0},     # all of GAP A
                {"start": 15.0, "end": 16.0},
                {"start": 19.0, "end": 20.0},
            ],
        })


def run_gaps(root):
    r = subprocess.run(
        [PY, "-m", "lazydit.prep.gaps", "--root", root],
        cwd=os.path.join(REPO, "src"), capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise AssertionError(f"gaps.py exited {r.returncode}\nSTDOUT:{r.stdout}\nSTDERR:{r.stderr}")
    with open(os.path.join(root, "out/signals/gap_candidates.json"), encoding="utf-8") as f:
        return f.read()


EXPECTED_KEYS = {
    "id", "start", "end", "duration", "prev_segment", "next_segment",
    "silence_fraction", "has_speech_event", "removable_default", "explanation",
}


def main():
    failures = []

    # --- VAD path -----------------------------------------------------------
    with tempfile.TemporaryDirectory() as root:
        build_workspace(root, with_vad=True)
        gaps = {g["start"]: g for g in json.loads(run_gaps(root))["gaps"]}
        if 5.0 not in gaps or 15.0 not in gaps:
            failures.append(f"expected gaps starting at 5.0 and 15.0, got {sorted(gaps)}")
        else:
            gap_a, gap_b = gaps[5.0], gaps[15.0]
            for g in (gap_a, gap_b):
                if not g["id"].startswith(f"{FILE_ID}/gap"):
                    failures.append(f"bad gap id: {g['id']}")
            if set(gap_a) != EXPECTED_KEYS:
                failures.append(f"schema drift: {set(gap_a) ^ EXPECTED_KEYS}")
            # GAP A: VAD says pure silence, no speech -> removable
            if gap_a["has_speech_event"] is not False:
                failures.append("GAP A: VAD has no speech here; has_speech_event should be False")
            if gap_a["removable_default"] is not True:
                failures.append("GAP A: VAD-silent gap must be removable_default=True")
            # GAP B: VAD speech interval overlaps -> NOT removable
            if gap_b["has_speech_event"] is not True:
                failures.append("GAP B: VAD speech overlaps; has_speech_event should be True")
            if gap_b["removable_default"] is not False:
                failures.append("GAP B: VAD-speech gap must be removable_default=False")

    # --- no-VAD path: graceful, not-removable, deterministic, NO crash ------
    with tempfile.TemporaryDirectory() as root_a, tempfile.TemporaryDirectory() as root_b:
        build_workspace(root_a, with_vad=False)
        out_no_vad = run_gaps(root_a)                       # must NOT crash
        nv = {g["start"]: g for g in json.loads(out_no_vad)["gaps"]}
        if not nv:
            failures.append("no-VAD: expected gaps to still be emitted")
        if any(g["removable_default"] for g in nv.values()):
            failures.append("no-VAD: every gap must default to removable_default=False (no silence info)")
        if any(g["has_speech_event"] for g in nv.values()):
            failures.append("no-VAD: has_speech_event must be False (no VAD speech intervals)")
        build_workspace(root_b, with_vad=False)
        out_no_vad_2 = run_gaps(root_b)
        if out_no_vad.replace(root_a, "<ROOT>") != out_no_vad_2.replace(root_b, "<ROOT>"):
            failures.append("no-VAD output not deterministic across runs")

    if failures:
        for f in failures:
            print("  -", f)
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
