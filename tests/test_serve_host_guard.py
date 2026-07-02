#!/usr/bin/env python3
"""
Standalone, offline test for the studio's unsafe-host guard (stdlib only): `lazydit.studio.server.run`
must refuse to bind a non-loopback host (e.g. "0.0.0.0") unless allow_unsafe_host=True is passed, and
it must refuse BEFORE any socket is bound (the studio has no authentication, so a silent bind on a LAN
interface would be a real exposure, not just a bad UX).

To prove "before any socket is bound" without actually opening a network socket, ThreadingHTTPServer is
monkeypatched to a stub that raises a distinct sentinel exception instead of binding. If the guard
fires first, the sentinel is never raised (RuntimeError comes back instead); if the guard passes, the
sentinel IS raised (proving execution reached server construction) with no real socket ever touched.

Run:  .venv/bin/python tests/test_serve_host_guard.py
Exits 0 + prints PASS on success; prints FAIL ... and exits 1 otherwise. Not a pytest module on purpose.
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from lazydit.studio import server as S  # noqa: E402

_FAILURES = []


def check(cond, msg):
    """Record a failure (with msg) when cond is false."""
    if not cond:
        _FAILURES.append(msg)


class _ReachedServerConstruction(Exception):
    """Sentinel raised by the ThreadingHTTPServer stub: proves the guard let execution through
    WITHOUT actually binding a socket."""


def _run_with_stubbed_server(**kwargs):
    """Call S.run() with ThreadingHTTPServer replaced by a stub that raises _ReachedServerConstruction
    instead of binding, so a "guard passed" run never touches the network. Restores the real class
    afterward regardless of outcome."""
    orig = S.ThreadingHTTPServer

    def _stub(*a, **kw):
        raise _ReachedServerConstruction("stub: would have bound a socket here")

    S.ThreadingHTTPServer = _stub
    try:
        S.run(**kwargs)
    finally:
        S.ThreadingHTTPServer = orig


def test_unsafe_host_blocked_before_bind():
    tmp = tempfile.mkdtemp(prefix="lazydit_servetest_")
    try:
        _run_with_stubbed_server(root=tmp, port=0, host="0.0.0.0", allow_unsafe_host=False)
        check(False, "run() should have raised RuntimeError for host=0.0.0.0 without allow_unsafe_host")
    except RuntimeError as e:
        check("allow-unsafe-host" in str(e), f"RuntimeError should point at the escape hatch, got: {e}")
    except _ReachedServerConstruction:
        check(False, "guard did not fire — execution reached server construction for an unsafe host")
    except Exception as e:
        check(False, f"expected RuntimeError, got {type(e).__name__}: {e}")


def test_unsafe_host_blocked_even_with_alias_forms():
    # the guard's allowlist is host string identity ("127.0.0.1" / "localhost" / "::1"); anything else
    # (including other loopback-ish spellings) must still be refused without the flag.
    for host in ("0.0.0.0", "192.168.1.50", "::"):
        tmp = tempfile.mkdtemp(prefix="lazydit_servetest_")
        try:
            _run_with_stubbed_server(root=tmp, port=0, host=host, allow_unsafe_host=False)
            check(False, f"run() should have raised RuntimeError for host={host!r} without allow_unsafe_host")
        except RuntimeError:
            pass
        except _ReachedServerConstruction:
            check(False, f"guard did not fire for host={host!r}")
        except Exception as e:
            check(False, f"host={host!r}: expected RuntimeError, got {type(e).__name__}: {e}")


def test_safe_host_passes_guard():
    tmp = tempfile.mkdtemp(prefix="lazydit_servetest_")
    try:
        _run_with_stubbed_server(root=tmp, port=0, host="127.0.0.1", allow_unsafe_host=False)
        check(False, "run() should have reached server construction for a loopback host")
    except _ReachedServerConstruction:
        pass  # expected: the guard let a loopback host through with no --allow-unsafe-host needed
    except RuntimeError as e:
        check(False, f"loopback host should pass the guard without allow_unsafe_host, but it raised: {e}")


def test_unsafe_host_passes_guard_when_explicitly_allowed():
    tmp = tempfile.mkdtemp(prefix="lazydit_servetest_")
    try:
        _run_with_stubbed_server(root=tmp, port=0, host="0.0.0.0", allow_unsafe_host=True)
        check(False, "run() should have reached server construction when allow_unsafe_host=True")
    except _ReachedServerConstruction:
        pass  # expected: the explicit opt-in lets a non-loopback host through
    except RuntimeError as e:
        check(False, f"allow_unsafe_host=True should pass the guard, but it raised: {e}")


def main():
    test_unsafe_host_blocked_before_bind()
    test_unsafe_host_blocked_even_with_alias_forms()
    test_safe_host_passes_guard()
    test_unsafe_host_passes_guard_when_explicitly_allowed()
    if _FAILURES:
        print("FAIL")
        for m in _FAILURES:
            print(f"  - {m}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
