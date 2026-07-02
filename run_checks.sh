#!/usr/bin/env bash
# 1) Unit suite: stdlib-only offline tests (no fixtures needed) — run FIRST so a logic regression
#    fails fast before the fixture-dependent harness meta-test below.
# 2) Meta-test of the evaluation harness: it must CATCH bad decisions (red) AND ACCEPT correct
#    decisions (green). Run inside the venv (needs `lazydit` importable); supply your own gitignored
#    fixture/ + sample/ (see README).
set -uo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

echo "== unit tests =="
"$PY" tests/run.py || { echo "unit tests FAILED — fix before the harness meta-test"; exit 1; }
echo
echo "== eval harness meta-test (needs sample/ fixtures) =="
$PY -m lazydit.eval.evaluate --decisions sample/decisions.json         --out out/fail; red=$?
$PY -m lazydit.eval.evaluate --decisions sample/decisions_correct.json --out out/pass; green=$?

echo
echo "red  (seeded-fault decisions) exit=$red   (expect 2 = FAIL)"
echo "green(correct decisions)      exit=$green (expect 0 = PASS)"
if [ "$red" -eq 2 ] && [ "$green" -eq 0 ]; then
  echo "HARNESS OK: catches bad decisions AND accepts good ones."
  exit 0
fi
echo "HARNESS BROKEN: red/green did not behave as expected."
exit 1
