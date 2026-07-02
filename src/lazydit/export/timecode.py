#!/usr/bin/env python3
"""timecode.py — source probing + frame-quantized time formatting for the export stage.

ffprobe the source for fps/duration, map WSL paths to Windows `file://` URLs (Resolve runs on Windows,
so the asset must point at the drive path, not the /mnt mount), and convert source seconds to whole
frames / FCPXML rational-seconds / CMX3600 timecode. The single home for the frame math the cut hinges
on."""
from __future__ import annotations

import os
import subprocess
import sys
import urllib.parse


def ffprobe_fps(src: str) -> tuple[int, int]:
    """Exact frame rate as (num, den), e.g. (30, 1) or (30000, 1001). Defaults to 30/1 (with a warning)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "default=nw=1:nk=1", src],
            capture_output=True, text=True, check=True).stdout.strip()
        num, den = (out.split("/") + ["1"])[:2] if out else ("30", "1")
        num, den = int(num), int(den or 1)
        return (num, den) if num else (30, 1)
    except Exception as e:
        print(f"WARNING: ffprobe could not read fps of {src} ({e}); assuming 30/1", file=sys.stderr)
        return 30, 1


def ffprobe_duration(src: str):
    """Source duration in seconds (mirrors ingest.ffprobe_duration), or None (with a warning) on failure."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", src], capture_output=True, text=True, check=True).stdout.strip()
        return float(out)
    except Exception as e:
        print(f"WARNING: ffprobe could not read duration of {src} ({e}); assuming unknown", file=sys.stderr)
        return None


def ffprobe_dimensions(src: str):
    """Video frame size as (width, height) in pixels, or (None, None) (with a warning) on failure —
    the caller falls back to 1920x1080 only then, so a non-1080p capture imports at its real size."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", src],
            capture_output=True, text=True, check=True).stdout.strip()
        w, h = out.split("x")[:2]
        return int(w), int(h)
    except Exception as e:
        print(f"WARNING: ffprobe could not read dimensions of {src} ({e}); assuming 1920x1080",
              file=sys.stderr)
        return None, None


def wsl_to_file_url(path: str) -> str:
    """/mnt/c/Users/.../x.mkv -> file://localhost/C:/Users/.../x.mkv (URL-encoded). Resolve runs on
    Windows, so the asset must point at the Windows drive path, not the WSL mount."""
    p = os.path.abspath(path)
    if p.startswith("/mnt/") and len(p) > 6 and p[6] == "/":
        drive = p[5].upper()
        enc = urllib.parse.quote(p[7:])
        return f"file://localhost/{drive}:/{enc}"
    return "file://" + urllib.parse.quote(p)


def frame_of(t: float, num: int, den: int) -> int:
    """Source seconds -> nearest whole frame index at fps num/den."""
    return round(t * num / den)


def fcp_time(frames: int, num: int, den: int) -> str:
    """A whole number of frames as an FCPXML rational-seconds string, e.g. 90 frames @30 -> '90/30s'."""
    return f"{frames * den}/{num}s"


def tc_ndf(frames: int, fps_int: int) -> str:
    """Absolute frame count -> non-drop-frame timecode HH:MM:SS:FF.

    Always NON-DROP, even at 29.97/59.94 (fps_int = round(num/den) = 30/60): the EDL is a cut-only
    fallback for re-import, where consistent NDF counting round-trips cleanly. Wall-clock drift vs
    drop-frame is cosmetic here — the FCPXML carries the frame-exact rational-seconds times."""
    f = frames % fps_int
    s = frames // fps_int
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}:{f:02d}"
