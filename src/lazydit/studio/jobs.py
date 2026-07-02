"""Single-slot background job runner: at most one pipeline stage runs at a time."""
import threading
import time

from lazydit import proc


class Jobs:
    """Single-slot background job runner: at most one stage runs at a time, its log buffered for UI polling.
    The live subprocess is stashed per job (via proc's per-thread spawn hook) so a running stage can be
    cancelled; stages resume from finished work, so terminating one mid-run is safe."""

    def __init__(self):
        """Start with no current job; lock guards the one-at-a-time start check."""
        self.lock = threading.Lock()
        self.cur = None

    def start(self, name, target) -> bool:
        """Start target(emit) on a daemon thread if idle; return False if a job is already running.
        The emit closure buffers log lines (capped to keep memory bounded); the worker registers a spawn
        hook so cancel() can reach the live subprocess."""
        with self.lock:
            if self.cur and self.cur["running"]:
                return False
            self.cur = {"name": name, "running": True, "done": False, "error": None,
                        "cancelled": False, "proc": None, "log": [], "t0": time.time()}
        cur = self.cur

        def emit(line):
            cur["log"].append(str(line))
            if len(cur["log"]) > 600:
                del cur["log"][:-400]

        def worker():
            proc._set_spawn_hook(lambda p: cur.__setitem__("proc", p))
            try:
                target(emit)
            except Exception as e:
                cur["error"] = "cancelled" if cur["cancelled"] else str(e)
                emit(f"ERROR: {e}")
            finally:
                proc._set_spawn_hook(None)
                cur["running"] = False
                cur["done"] = True
        threading.Thread(target=worker, daemon=True).start()
        return True

    def cancel(self) -> bool:
        """Terminate the running stage's current subprocess (SIGTERM). Stages resume from finished work,
        so a terminate mid-stage is safe. Returns True if a running job was signalled."""
        c = self.cur
        if not c or not c["running"]:
            return False
        c["cancelled"] = True
        p = c.get("proc")
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except (OSError, ValueError):
                pass
        return True

    def snapshot(self):
        """Current job state for /api/jobs/current: running/done/error/cancelled, the log tail, and elapsed."""
        c = self.cur
        if not c:
            return {"running": False, "name": None, "log": [], "done": False, "error": None,
                    "cancelled": False}
        return {"running": c["running"], "name": c["name"], "done": c["done"],
                "error": c["error"], "cancelled": c["cancelled"], "log": c["log"][-200:],
                "elapsed": round(time.time() - c["t0"], 1)}
