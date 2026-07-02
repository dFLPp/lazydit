"""On-demand browser-playable proxy build (reuse / container-remux / scaled re-encode)."""
import json
import os

from lazydit import pipeline as P


def _source_sig(src: str) -> dict:
    """Identity of a source file for proxy staleness checks: its absolute path, byte size, and mtime."""
    st = os.stat(src)
    return {"src": os.path.abspath(src), "size": st.st_size, "mtime": st.st_mtime}


def _sidecar_ok(src: str, sidecar: str) -> bool:
    """True when the sidecar JSON records the CURRENT source (same path/size/mtime). A mismatch means the
    source was replaced under the same project, so the cached proxy is stale and must be rebuilt."""
    try:
        rec = json.load(open(sidecar, encoding="utf-8"))
    except (OSError, ValueError):
        return False
    sig = _source_sig(src)
    return (rec.get("src") == sig["src"] and rec.get("size") == sig["size"]
            and abs(float(rec.get("mtime", -1)) - sig["mtime"]) < 1e-6)


def ensure_proxy(src: str, proxy: str, scale, emit=print):
    """Build (once) a browser-playable proxy for src: reuse only when a matching sidecar proves it was built
    from the current source, else a scaled re-encode when scale is given, otherwise a no-re-encode container
    remux. Builds to a .part file and atomically replaces on success — a killed ffmpeg never leaves a
    truncated proxy that would be reused forever. Returns the proxy path."""
    sidecar = proxy + ".json"
    if os.path.exists(proxy) and os.path.getsize(proxy) > 0 and _sidecar_ok(src, sidecar):
        emit(f"[proxy] reuse {proxy}")
        return proxy
    # -protocol_whitelist file: never let ffmpeg treat src as a URL (http/rtmp/…) — blocks SSRF even if
    # a URL slips past the caller's validation. The proxy source is always a local video file.
    wl = ["-protocol_whitelist", "file"]
    part = proxy + ".part"
    if scale:
        cmd = ["ffmpeg", "-y", *wl, "-i", src, "-vf", f"scale=-2:{scale}", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "26", "-c:a", "aac", "-movflags", "+faststart", part]
        emit(f"[proxy] re-encoding a {scale}p proxy (one-time, slower)…")
    else:
        cmd = ["ffmpeg", "-y", *wl, "-i", src, "-c", "copy", "-movflags", "+faststart", part]
        emit("[proxy] one-time container remux (no re-encode)…")
    try:
        P._run(cmd, emit)
    except Exception:
        try:
            os.remove(part)          # a failed/killed ffmpeg leaves a truncated file — never publish it
        except OSError:
            pass
        raise
    os.replace(part, proxy)          # atomic publish: readers only ever see a complete proxy
    json.dump(_source_sig(src), open(sidecar, "w", encoding="utf-8"))
    emit("[proxy] done.")
    return proxy
