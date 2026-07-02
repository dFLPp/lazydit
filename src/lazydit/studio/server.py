#!/usr/bin/env python3
"""
server.py — the web studio's HTTP routing layer (stdlib only). Launched via `lazydit serve`.

Serves the one-page studio (index.html) + the export's sections.json + byte-range video, persists
per-flag/per-edit decisions to decisions.json, and exposes the pipeline stages (prep/decide/export/
render/proxy) as background jobs whose logs the UI polls. All stage logic lives in lazydit.pipeline so the
CLI and the UI run the exact same code.

Generic HTTP plumbing (JSON/file/body/range) lives in `http_util.BaseHandler`; the interchange
re-emit lives in `export_final`. This module is just app state + routing + the serve entry point.

Browser playback: H.264-in-MKV won't play in a browser, so a player proxy (a one-time `ffmpeg -c copy
... +faststart` container remux — no re-encode) is built on demand to <out/export>/proxy.mp4 and
streamed with HTTP range. This is a container swap for playback, not an edit render.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer

from lazydit import pipeline as P                   # stages + fold; the single source of truth
from lazydit.studio.export_final import export_final
from lazydit.studio.http_util import BaseHandler, valid_decisions_body
from lazydit.studio.proxy import ensure_proxy
from lazydit.studio.jobs import Jobs
from lazydit.studio.projects import Projects

HERE = os.path.dirname(os.path.abspath(__file__))   # the studio package dir (holds index.html)


# ----------------------------- HTTP handler --------------------------------------------

class Handler(BaseHandler):
    projects = None      # Projects manager (holds the active project root)
    proxy_scale = None
    jobs = None

    # All paths below follow the active project, so switching is just a pointer move.
    @property
    def root_dir(self):
        """Active project root (every request is scoped to it)."""
        return self.projects.active

    @property
    def out_dir(self):
        """Active project's out/export dir (sections, decisions, proxy, renders)."""
        return os.path.join(self.root_dir, "out", "export")

    @property
    def proxy(self):
        """Path to the active project's browser-playable proxy.mp4."""
        return os.path.join(self.out_dir, "proxy.mp4")

    @property
    def sections_path(self):
        """Path to the active project's exported sections.json."""
        return os.path.join(self.out_dir, "sections.json")

    @property
    def decisions_path(self):
        """Path to the active project's persisted decisions.json (flags + manual edits)."""
        return os.path.join(self.out_dir, "decisions.json")

    def _safe_media_src(self, src):
        """Validate a client-supplied media path before it reaches ffmpeg. The studio is a local,
        single-user tool, not a public file server: reject URL-like inputs (no http(s)/SSRF) and require
        an existing regular file with a known video extension AFTER realpath (so `..`/symlinks can't
        redirect to an arbitrary non-video). Returns the resolved path, or None if unsafe. Defense in
        depth with the loopback bind and ffmpeg's -protocol_whitelist file."""
        if not src or not isinstance(src, str) or "://" in src:
            return None
        real = os.path.realpath(src)
        if not os.path.isfile(real) or not real.lower().endswith(P.VIDEO_EXTS):
            return None
        return real

    def do_GET(self):
        """Route GETs: the studio page, proxy/final video, and the read-only status/jobs/projects/
        sections/decisions JSON endpoints."""
        if not self._guard("GET"):
            return
        p = self.path.split("?", 1)[0]
        if p == "/":
            self._file(os.path.join(HERE, "index.html"), "text/html; charset=utf-8")
        elif p == "/video":
            self._serve_media(self.proxy, "preview — build it first")
        elif p == "/final":
            self._serve_media(os.path.join(self.out_dir, "final.mp4"), "rendered video — render first")
        elif p == "/api/status":
            self._json(P.status(self.root_dir))
        elif p == "/api/jobs/current":
            self._json(self.jobs.snapshot())
        elif p == "/api/projects":
            self._json({"projects": self.projects.list(), "active": self.projects.active,
                        "active_name": self.projects.name(self.projects.active)})
        elif p == "/api/sections":
            self._file(self.sections_path, "application/json; charset=utf-8")
        elif p == "/api/decisions":
            if os.path.exists(self.decisions_path):
                self._file(self.decisions_path, "application/json; charset=utf-8")
            else:
                self._json({"version": 1, "flags": {}, "edits": {"cut": [], "restore": []}})
        else:
            self.send_error(404)

    def _start_job(self, name, target):
        """Kick off a background stage and report whether it started or the runner was busy."""
        ok = self.jobs.start(name, target)
        self._json({"started": ok, "busy": not ok})

    def do_POST(self):
        """Route POSTs: persist decisions, launch the pipeline stages (prep/decide/export/render/proxy)
        as jobs, synchronously re-emit final interchange, and create/open projects."""
        if not self._guard("POST"):
            return
        p = self.path.split("?", 1)[0]
        b = self._body()
        root = self.root_dir
        if p == "/api/decisions":
            # A malformed/non-JSON body parses to {} upstream; persisting it verbatim would WIPE the file.
            if not valid_decisions_body(b):
                self._json({"error": "body must be a JSON object with flags/edits"}, 400); return
            # Pin the save to the project the client was editing: a save in flight during a switch must NOT
            # land in the newly-active project. `root` is transport metadata, not a decision — strip it.
            target = os.path.abspath(b.pop("root", None) or root)
            if target not in {os.path.abspath(r) for r in self.projects.roots()}:
                self._json({"error": "unknown project for this save"}, 409); return
            out_dir = os.path.join(target, "out", "export")
            dec_path = os.path.join(out_dir, "decisions.json")
            b["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            os.makedirs(out_dir, exist_ok=True)
            tmp = f"{dec_path}.{threading.get_ident():x}.tmp"   # per-thread tmp: ThreadingHTTPServer serves saves concurrently, so a shared .tmp races (one os.replace consumes it, the rest crash)
            json.dump(b, open(tmp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
            os.replace(tmp, dec_path)
            self._json({"ok": True})
        elif p == "/api/jobs/cancel":
            self._json({"cancelled": self.jobs.cancel()})
        elif p == "/api/prep":
            try:
                cfg = {"src": b.get("src"), "start": float(b.get("start", 0)),
                       "end": float(b.get("end", 0)),
                       "lang": b.get("lang"), "asr_vad": b.get("asr_vad"),
                       "asr_model": b.get("asr_model"), "asr_device": b.get("asr_device")}
            except (TypeError, ValueError):
                self._json({"error": "start/end must be numbers"}, 400); return
            if not cfg["src"]:
                self._json({"error": "src required"}, 400); return
            self._start_job("prep", lambda emit: P.prep(root, cfg, emit))
        elif p == "/api/decide":
            # claude_args is deliberately NOT read from the HTTP body: it would let a request splice
            # arbitrary flags (e.g. --permission-mode bypassPermissions) into the local Claude Code CLI.
            # Set CLAUDE_CODE_ARGS in the server's OWN environment if you need extra flags.
            try:
                cfg = {"provider": b.get("provider", "codex_cli"),
                       "batch_size": int(b.get("batch_size", 10)),
                       "no_resume": bool(b.get("no_resume"))}
            except (TypeError, ValueError):
                self._json({"error": "batch_size must be an integer"}, 400); return
            self._start_job("decide", lambda emit: P.decide(root, cfg, emit))
        elif p == "/api/export":
            self._start_job("export", lambda emit: P.export(root, {}, emit))
        elif p == "/api/render":
            self._start_job("render", lambda emit: P.render(root, {}, emit))
        elif p == "/api/proxy":
            raw = (json.load(open(self.sections_path, encoding="utf-8")).get("source")
                   if os.path.exists(self.sections_path) else None) or b.get("src")
            src = self._safe_media_src(raw)
            if not src:
                self._json({"error": "no valid source video for this project yet — prep or import a video first"}, 400); return
            proxy = self.proxy
            self._start_job("proxy", lambda emit: ensure_proxy(src, proxy, self.proxy_scale, emit))
        elif p == "/api/export-final":
            res = export_final(self.out_dir)
            self._json(res, 400 if res.get("error") else 200)
        elif p == "/api/projects/new":
            path = (b.get("path") or b.get("name") or "").strip()
            if not path:
                self._json({"error": "a workspace folder path is required"}, 400); return
            try:
                newroot = self.projects.create(path)
            except (FileExistsError, OSError, ValueError) as e:
                self._json({"error": str(e)}, 400); return
            self.projects.open(newroot)                  # make the new project active
            started = False
            if b.get("src"):                             # import = create + prep, in one go
                try:
                    cfg = {"src": b.get("src"), "start": float(b.get("start", 0)),
                           "end": float(b.get("end", 0)),
                           "lang": b.get("lang"), "asr_vad": b.get("asr_vad"),
                           "asr_model": b.get("asr_model"), "asr_device": b.get("asr_device")}
                except (TypeError, ValueError):
                    self._json({"error": "start/end must be numbers"}, 400); return
                started = self.jobs.start("prep", lambda emit: P.prep(newroot, cfg, emit))
            self._json({"ok": True, "root": newroot, "name": self.projects.name(newroot),
                        "started": started})
        elif p == "/api/projects/open":
            try:
                r = self.projects.open(b.get("root"))
            except ValueError as e:
                self._json({"error": str(e)}, 404); return
            os.makedirs(os.path.join(r, "out", "export"), exist_ok=True)
            self._json({"ok": True, "root": r, "name": self.projects.name(r), "status": P.status(r)})
        else:
            self.send_error(404)


# ----------------------------- entry (called by `lazydit serve`) --------------------------

def run(root, port=8000, proxy_scale=None, host="127.0.0.1", allow_unsafe_host=False):
    """Wire up the Projects/Jobs state on Handler and serve the studio forever (until Ctrl-C).
    `root` is the initial workspace; the studio can open/create any other folder at runtime.
    Binds LOOPBACK by default: the studio has NO authentication and exposes local-file + job endpoints,
    so it must not be reachable off-box. Passing a non-loopback host requires allow_unsafe_host=True."""
    if host not in ("127.0.0.1", "localhost", "::1") and not allow_unsafe_host:
        raise RuntimeError("refusing to bind the no-auth studio outside loopback; add "
                           "--allow-unsafe-host only on a trusted network")
    root = os.path.abspath(root)
    Handler.projects = Projects(root)
    Handler.proxy_scale = proxy_scale
    Handler.jobs = Jobs()
    # Loopback bind: enforce the Host allowlist (DNS-rebinding guard). A non-loopback bind is the explicit,
    # opt-in unsafe LAN posture where the Host is an arbitrary LAN name/IP, so the allowlist can't apply.
    loopback = host in ("127.0.0.1", "localhost", "::1")
    Handler.host_enforce = loopback
    Handler.bound_host = host if loopback else None
    os.makedirs(os.path.join(root, "out", "export"), exist_ok=True)

    httpd = ThreadingHTTPServer((host, port), Handler)
    st = P.status(root)
    print(f"[studio] workspace={root}")
    print(f"[studio] exported={st['exported']} planned={st['planned']} "
          f"flags={st.get('n_flags', '-')} clips={st.get('n_clips', '-')}")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[studio] WARNING: bound {host} — the studio has NO auth; only do this on a trusted LAN")
    shown = "localhost" if host in ("0.0.0.0", "::") else host
    print(f"[studio] open  http://{shown}:{port}/   (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[studio] stopped.")
    return 0


def main():
    """Standalone entry: parse server args and call run() (normally invoked via `lazydit serve`)."""
    ap = argparse.ArgumentParser(description="Web studio server (prefer `lazydit serve`).")
    ap.add_argument("--root", "--workspace", dest="root", default=os.getcwd(),
                    help="initial workspace dir (default: current dir)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--proxy-scale", type=int)
    ap.add_argument("--host", default="127.0.0.1",
                   help="bind address (default loopback); 0.0.0.0 exposes the no-auth studio on the LAN")
    ap.add_argument("--allow-unsafe-host", action="store_true",
                   help="required with --host outside loopback; the studio has no authentication")
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.allow_unsafe_host:
        ap.error("--host outside loopback requires --allow-unsafe-host; the studio has no authentication")
    return run(a.root, a.port, a.proxy_scale, a.host, a.allow_unsafe_host)


if __name__ == "__main__":
    sys.exit(main())
