#!/usr/bin/env python3
"""proc.py — low-level helpers for running pipeline stages as subprocesses and streaming their output.

Shared by lazydit.pipeline (the stage chain) and lazydit.render (final ffmpeg assembly). Deliberately tiny and
dependency-free (stdlib only) so it sits at the bottom of the import graph and neither importer forms a
cycle."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading

_spawn = threading.local()   # per-thread spawn listener (a job runner registers one to capture the Popen)


def _emit_print(line):
    """Default emit sink for CLI runs: print each line immediately (unbuffered)."""
    print(line, flush=True)


def _set_spawn_hook(hook):
    """Register a per-thread callback invoked with each subprocess this thread spawns via _run, so a job
    runner can capture the live process for cancellation. Pass None to clear it."""
    _spawn.hook = hook


def _run(cmd, emit, env=None, on_spawn=None):
    """Run a command, streaming combined stdout/stderr to emit(). Raises on non-zero exit. The Popen is
    passed to on_spawn (or, if unset, the per-thread hook from _set_spawn_hook) right after spawn."""
    emit("$ " + " ".join(shlex.quote(c) for c in cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, env=env)
    hook = on_spawn or getattr(_spawn, "hook", None)
    if hook is not None:
        try:
            hook(p)
        except Exception:           # a buggy listener must never take down the run
            pass
    for line in p.stdout:
        emit(line.rstrip("\n"))
    p.wait()
    if p.returncode != 0:
        if len(cmd) > 2 and cmd[1] == "-m":
            name = cmd[2]                     # `python -m lazydit.<stage>` -> name the stage module
        else:
            name = os.path.basename(cmd[0])   # the real program (e.g. ffmpeg), never a leading flag
        raise RuntimeError(f"`{name}` exited {p.returncode}")
    return 0


def _stage(root, module, *args):
    """Build the command to run a stage as an installed module against workspace <root>:
    `python -m lazydit.<module> --root <root> ...` — so no code is ever copied per-project."""
    return [sys.executable, "-m", module, "--root", root, *map(str, args)]


def _lang_args(cfg):
    """`['--lang', <lang>]` for the language-aware prep stages, or `[]` if no language is set
    (the stages then fall back to their own $LAZYDIT_LANG/pt_br default)."""
    lang = cfg.get("lang")
    return ["--lang", lang] if lang else []
