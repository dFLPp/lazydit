#!/usr/bin/env python3
"""http_util.py — generic stdlib HTTP plumbing shared by the studio server: JSON / whole-file
responses, request-body parsing, and byte-range media streaming. App-specific routing and state live in
server.py; this base class is deliberately dependency-free (stdlib only) and reusable."""
from __future__ import annotations

import json
import os
import re
from http.server import BaseHTTPRequestHandler

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def host_allowed(host_header, bound_host=None):
    """True when a request's Host header names loopback (or the actually-bound host). Rejects DNS-rebinding
    where a hostile page resolves an attacker domain to 127.0.0.1 to reach the no-auth studio, and the
    no-preflight cross-site POSTs that ride an off-box Host."""
    raw = (host_header or "").strip()
    if not raw:
        return False
    if raw.startswith("["):                       # bracketed IPv6, optionally with :port
        host = raw[1:raw.index("]")] if "]" in raw else raw
    else:                                          # host or host:port (bare IPv6 has >1 colon, keep as-is)
        host = raw.rsplit(":", 1)[0] if raw.count(":") == 1 else raw
    allowed = set(LOOPBACK_HOSTS)
    if bound_host:
        allowed.add(bound_host)
    return host in allowed


def valid_decisions_body(b):
    """True when a POSTed /api/decisions body is a JSON object carrying decisions (flags/edits). A
    malformed body parses to {} upstream, so this also rejects the wipe-decisions-with-garbage case."""
    return isinstance(b, dict) and ("flags" in b or "edits" in b)


class BaseHandler(BaseHTTPRequestHandler):
    """BaseHTTPRequestHandler plus the studio's response helpers (JSON, whole-file, body parse) and a
    chunked byte-range media streamer. Subclass and add do_GET/do_POST routing + app state."""

    host_enforce = True     # loopback Host-header allowlist on (safe default); server disables for LAN binds
    bound_host = None       # the actually-bound address, added to the Host allowlist when set

    def log_message(self, *a):
        """Silence BaseHTTPRequestHandler's per-request stderr logging."""
        pass

    def _guard(self, method):
        """Per-request security gate. Enforces the loopback Host-header allowlist (DNS-rebinding /
        no-preflight cross-site defense) and, for request bodies, an application/json content-type. Sends
        the rejection and returns False when the request is refused; returns True to proceed."""
        if self.host_enforce and not host_allowed(self.headers.get("Host"), self.bound_host):
            self.send_error(403, "host not allowed")
            return False
        if method == "POST":
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._json({"error": "Content-Type must be application/json"}, 415)
                return False
        return True

    def _json(self, obj, code=200):
        """Send obj as a JSON response with the given status code."""
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype):
        """Send a whole file with content-type ctype; 404 if it can't be read."""
        try:
            body = open(path, "rb").read()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        """Parse the request body as JSON, returning {} on empty or malformed input."""
        n = int(self.headers.get("Content-Length", 0))
        try:
            return json.loads(self.rfile.read(n) or b"{}") if n else {}
        except json.JSONDecodeError:
            return {}

    def _serve_media(self, path, what="preview"):
        """Stream a media file with HTTP byte-range support (206 on Range); 409 if it doesn't exist yet.
        Writes in chunks and tolerates client disconnects."""
        if not os.path.exists(path):
            self._json({"error": f"no {what} yet"}, 409)
            return
        size = os.path.getsize(path)
        if size == 0:            # a promised byte on an empty file hangs the client — answer empty at once
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = RANGE_RE.search(rng)
            if m:
                g1, g2 = m.group(1), m.group(2)
                if g1 == "" and g2 != "":         # suffix range `bytes=-N`: the LAST N bytes
                    start = max(0, size - int(g2))
                    end = size - 1
                else:
                    start = int(g1) if g1 else 0
                    end = int(g2) if g2 else size - 1
        end = min(end, size - 1)
        start = max(0, min(start, end))
        length = end - start + 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(262144, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)
