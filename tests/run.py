#!/usr/bin/env python3
"""run.py — run every tests/test_*.py as a standalone script; exit non-zero if any fail.

Each test is a stdlib-only script that inserts ../src on sys.path, prints PASS/FAIL (or SKIP: ... with
exit 0 for a missing optional dependency), and sets its exit code. This runner discovers + executes them
with the SAME interpreter, captures + echoes their output unchanged, and aggregates the result, so
`./.venv/bin/python tests/run.py` (or `run_checks.sh`) is the one command that gates the unit suite.

A test that exits 0 but printed a line starting with "SKIP:" is reported as SKIP, not PASS: visible in
the summary, but it does not fail the suite. Any non-zero exit is always FAIL.
"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    tests = sorted(t for t in glob.glob(os.path.join(HERE, "test_*.py")))
    failed = []
    skipped = []
    for t in tests:
        name = os.path.basename(t)
        r = subprocess.run([sys.executable, t], capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        skip = r.returncode == 0 and any(line.startswith("SKIP:") for line in r.stdout.splitlines())
        if r.returncode != 0:
            status, bucket = "FAIL", failed
        elif skip:
            status, bucket = "SKIP", skipped
        else:
            status, bucket = "PASS", None
        if bucket is not None:
            bucket.append(name)
        print(f"  {status}  {name}")
    print()
    if failed:
        print(f"UNIT TESTS FAILED ({len(failed)}/{len(tests)}): {failed}")
        return 1
    if skipped:
        print(f"ALL UNIT TESTS PASSED ({len(tests) - len(skipped)} pass / {len(skipped)} skip)")
    else:
        print(f"ALL UNIT TESTS PASSED ({len(tests)}/{len(tests)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
