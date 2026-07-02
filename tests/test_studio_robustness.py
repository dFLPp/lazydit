#!/usr/bin/env python3
"""
Standalone, offline test for the studio's robustness guards (stdlib only):
  * http_util.valid_decisions_body — reject garbage/non-dict/missing keys, accept a real flags body
  * http_util.host_allowed         — loopback Host-header allowlist (DNS-rebinding guard)
  * proxy._source_sig/_sidecar_ok  — proxy sidecar match vs. a replaced source
  * proc._run(on_spawn=...)        — the spawn hook receives the live Popen; failure names the program

Run:  .venv/bin/python tests/test_studio_robustness.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit import proc  # noqa: E402
from lazydit.studio.http_util import host_allowed, valid_decisions_body  # noqa: E402
from lazydit.studio.proxy import _sidecar_ok, _source_sig  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


# --- decisions body guard -------------------------------------------------------

def test_valid_decisions_body():
    # a malformed body parses to {} upstream -> must be rejected so it can't wipe decisions.json
    check(not valid_decisions_body({}), "empty {} must be rejected (garbage-parse wipe guard)")
    check(not valid_decisions_body([1, 2]), "a JSON array must be rejected")
    check(not valid_decisions_body("flags"), "a JSON string must be rejected")
    check(not valid_decisions_body(5), "a JSON number must be rejected")
    check(not valid_decisions_body(None), "None must be rejected")
    check(not valid_decisions_body({"version": 1}), "a dict without flags/edits must be rejected")
    check(valid_decisions_body({"flags": {}}), "a flags body must be accepted")
    check(valid_decisions_body({"edits": {"cut": [], "restore": []}}), "an edits body must be accepted")


# --- Host-header allowlist -------------------------------------------------------

def test_host_allowed():
    for ok in ("127.0.0.1", "127.0.0.1:8000", "localhost", "localhost:8000", "::1", "[::1]", "[::1]:8000"):
        check(host_allowed(ok), f"loopback host {ok!r} must be allowed")
    for bad in ("evil.com", "evil.com:8000", "attacker.example:80", "", None):
        check(not host_allowed(bad), f"off-box host {bad!r} must be rejected")
    # the actually-bound host is added to the allowlist (e.g. a named loopback alias)
    check(host_allowed("studio.local", "studio.local"), "the bound host must be allowed")
    check(not host_allowed("studio.local"), "an unbound custom host must be rejected")


# --- proxy sidecar staleness ----------------------------------------------------

def test_proxy_sidecar():
    d = tempfile.mkdtemp(prefix="lazydit_proxy_")
    src = os.path.join(d, "source.mkv")
    sidecar = os.path.join(d, "proxy.mp4.json")
    with open(src, "wb") as f:
        f.write(b"\x00" * 2048)
    import json
    json.dump(_source_sig(src), open(sidecar, "w", encoding="utf-8"))
    check(_sidecar_ok(src, sidecar), "a sidecar written from the current source must match")
    # replace the source (size + mtime change) -> the cached proxy is stale
    with open(src, "ab") as f:
        f.write(b"\x01" * 4096)
    check(not _sidecar_ok(src, sidecar), "a changed source must invalidate the sidecar")
    # a missing/corrupt sidecar never matches
    check(not _sidecar_ok(src, os.path.join(d, "nope.json")), "a missing sidecar must not match")
    open(os.path.join(d, "bad.json"), "w").write("{ not json")
    check(not _sidecar_ok(src, os.path.join(d, "bad.json")), "a corrupt sidecar must not match")


# --- proc._run spawn hook + failure naming --------------------------------------

def test_run_on_spawn():
    seen = []
    lines = []
    rc = proc._run([sys.executable, "-c", "print(1)"], lines.append, on_spawn=seen.append)
    check(rc == 0, "_run should return 0 on success")
    check(len(seen) == 1 and isinstance(seen[0], subprocess.Popen),
          "on_spawn must receive the live Popen")
    check(any(line.strip() == "1" for line in lines), "streamed output should reach emit()")


def test_run_failure_names_program():
    try:
        proc._run([sys.executable, "-c", "import sys; sys.exit(3)"], lambda _l: None)
        check(False, "_run must raise on non-zero exit")
    except RuntimeError as e:
        msg = str(e)
        check(os.path.basename(sys.executable) in msg, "failure should name the real program, not a flag")
        check("-c" not in msg, "failure must NOT name a leading flag like -c")
    # `python -m <module>` form names the module
    try:
        proc._run([sys.executable, "-m", "lazydit_no_such_module_xyz"], lambda _l: None)
        check(False, "_run must raise for a missing module")
    except RuntimeError as e:
        check("lazydit_no_such_module_xyz" in str(e), "the -m form should name the module")


def main():
    test_valid_decisions_body()
    test_host_allowed()
    test_proxy_sidecar()
    test_run_on_spawn()
    test_run_failure_names_program()
    if _FAILURES:
        print("FAIL")
        for m in _FAILURES:
            print(f"  - {m}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
