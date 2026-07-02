#!/usr/bin/env python3
"""
fcpxml.py — turn an EditorialPlan into a DaVinci Resolve-importable rough cut + review flags.

ZERO render. The AI is used as a first-pass + annotation layer, not as a finisher: the editable
timeline is the AUTO rough cut (only the cuts policy marked `safe_to_auto_apply` — silence/dead
air), and every judgment call the engine flagged becomes a jump-to marker you decide in Resolve.

Emits into <root>/out/export/:
  export.fcpxml  — the AUTO rough cut (kept intervals as back-to-back clips of the source),
                   with each review_region as a timeline marker (reason as note, severity prefix).
  sections.json  — the flag data model a future review UI consumes (source/timeline times + severity).
  export.edl     — CMX3600 cut-only fallback (no markers) for bulletproof import if FCPXML chokes.

This module holds the interchange WRITERS (FCPXML + EDL) and the export entry point. Frame/time + source
helpers live in `timecode`; the plan -> kept-intervals/flags resolution lives in `sections` (which reuses
plan.load_ctx to resolve every review_region.linked_ids to a source-time interval).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from xml.sax.saxutils import quoteattr

from lazydit.core import timeline as TL  # noqa: E402  (load_ctx; same ID->time math the engine uses)
from lazydit.core import workspace  # noqa: E402
from lazydit.export.sections import build_sections, load_keep_intervals
from lazydit.export.timecode import (  # noqa: F401  (ffprobe_duration re-exported for the studio facade)
    ffprobe_dimensions, ffprobe_duration, ffprobe_fps, fcp_time, frame_of, tc_ndf, wsl_to_file_url)


def _atomic_write_json(path, obj):
    """Write JSON via a temp sibling + os.replace so a torn write can never leave a half-written
    sections.json that bricks status/render/the studio picker."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ----------------------------- writers -------------------------------------------------

def write_fcpxml(path, src, intervals, sections, num, den, asset_dur_s,
                 width=1920, height=1080, timeline="proposed"):
    """Write the exported cut as FCPXML: kept intervals as back-to-back asset-clips of one source
    asset, each review section a timeline marker on its clip. `timeline` labels the project with the
    cut actually exported; `width`/`height` size the format resource (default 1080p). Returns timeline
    seconds."""
    # Drop sub-frame (zero-frame) kept intervals up front: a clip with starts[k]==ends[k] satisfies
    # NEITHER marker-placement branch (start<=fa<end is false, and fa<start is false at fa==start), so a
    # marker would silently fall through and pin to the WRONG next clip. Removing them keeps the clip
    # list, starts/ends, and by_clip indices consistent.
    intervals = [iv for iv in intervals
                 if frame_of(iv["end"], num, den) - frame_of(iv["start"], num, den) > 0]
    fps_int = round(num / den)
    # the asset must cover every clip's source range, so never let it be shorter than the last out-point
    last_end = frame_of(intervals[-1]["end"], num, den) if intervals else 0
    asset_frames = max(frame_of(asset_dur_s, num, den) if asset_dur_s else 0, last_end)
    name = os.path.splitext(os.path.basename(src))[0]
    url = wsl_to_file_url(src)

    # Markers attach to the clip whose SOURCE range contains the flag's source_start; a flag inside a
    # removed gap attaches to the next kept clip at its source-in. marker.start is in source-frame
    # coordinates (same reference frame as clip.start), bounded by [clip.start, clip.start+duration).
    by_clip: dict[int, list] = {}
    starts = [frame_of(iv["start"], num, den) for iv in intervals]
    ends = [frame_of(iv["end"], num, den) for iv in intervals]
    for sec in (sections if intervals else []):     # no clips -> nothing to pin a marker to
        fa = frame_of(sec["source_start"], num, den)
        ci = None
        for k in range(len(intervals)):
            if starts[k] <= fa < ends[k]:
                ci = k
                break
            if fa < starts[k]:               # in a gap before clip k -> pin to clip k's start
                ci, fa = k, starts[k]
                break
        if ci is None:                       # past the last kept frame -> last clip, last frame
            ci, fa = len(intervals) - 1, max(starts[-1], ends[-1] - 1)
        by_clip.setdefault(ci, []).append((fa, sec))

    label = f"{timeline.upper()} cut"
    L = ['<?xml version="1.0" encoding="UTF-8"?>', "<!DOCTYPE fcpxml>", '<fcpxml version="1.10">',
         "  <resources>",
         f'    <format id="r1" name="FFVideoFormat{fps_int}p" frameDuration="{fcp_time(1, num, den)}"'
         f' width="{width}" height="{height}" colorSpace="1-1-1 (Rec. 709)"/>',
         f'    <asset id="a1" name={quoteattr(name)} uid="a1" start="0s" hasVideo="1" hasAudio="1"'
         f' format="r1" videoSources="1" audioSources="1" audioChannels="2"'
         f' duration="{fcp_time(asset_frames, num, den)}">',
         f'      <media-rep kind="original-media" src={quoteattr(url)}/>',
         "    </asset>", "  </resources>", "  <library>",
         '    <event name="lazydit — AI edit">',
         f'      <project name={quoteattr(name + " — " + label + " + flags")}>']

    tl = 0
    clip_lines = []
    for k, iv in enumerate(intervals):
        fs, fe = starts[k], ends[k]
        dur = fe - fs
        if dur <= 0:
            continue
        offset = fcp_time(tl, num, den)
        head = (f'          <asset-clip ref="a1" offset="{offset}" name="clip{k:04d}"'
                f' start="{fcp_time(fs, num, den)}" duration="{fcp_time(dur, num, den)}"'
                ' format="r1" tcFormat="NDF"')
        mk = by_clip.get(k)
        if mk:
            clip_lines.append(head + ">")
            for fa, sec in sorted(mk, key=lambda x: x[0]):
                fa = min(max(fa, fs), fe - 1)
                note = f'{sec["severity"].upper()} — {sec["reason"]}'
                clip_lines.append(
                    f'            <marker start="{fcp_time(fa, num, den)}"'
                    f' duration="{fcp_time(1, num, den)}" value={quoteattr(note)}/>')
            clip_lines.append("          </asset-clip>")
        else:
            clip_lines.append(head + "/>")
        tl += dur

    L += [f'        <sequence format="r1" tcStart="0s" tcFormat="NDF" audioLayout="stereo"'
          f' audioRate="48k" duration="{fcp_time(tl, num, den)}">',
          "          <spine>"]
    L += clip_lines
    L += ["          </spine>", "        </sequence>", "      </project>",
          "    </event>", "  </library>", "</fcpxml>", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))
    return tl * den / num   # frames -> seconds (timeline duration)


def write_edl(path, src, intervals, num, den, timeline="proposed"):
    """Write the cut-only CMX3600 EDL fallback (no markers) — bulletproof import if FCPXML chokes.
    `timeline` labels the title with the cut actually exported."""
    fps_int = round(num / den)
    name = os.path.basename(src)
    L = [f"TITLE: lazydit {timeline.upper()} cut", "FCM: NON-DROP FRAME", ""]
    rec = 0
    for i, iv in enumerate(intervals, 1):
        fs, fe = frame_of(iv["start"], num, den), frame_of(iv["end"], num, den)
        dur = fe - fs
        if dur <= 0:
            continue
        L.append(f"{i:03d}  AX       B     C        "
                 f"{tc_ndf(fs, fps_int)} {tc_ndf(fe, fps_int)} "
                 f"{tc_ndf(rec, fps_int)} {tc_ndf(rec + dur, fps_int)}")
        L.append(f"* FROM CLIP NAME: {name}")
        rec += dur
    L.append("")
    open(path, "w", encoding="utf-8").write("\n".join(L))


# ----------------------------- main ----------------------------------------------------

def main() -> int:
    """CLI entry: load the plan + ctx, resolve fps/source, then write sections.json, export.fcpxml,
    and export.edl into out/export. Returns a process exit code (0 ok, 1 on missing source/intervals)."""
    ap = argparse.ArgumentParser(description="Export an EditorialPlan as a Resolve rough cut + flags.")
    workspace.add_root_arg(ap)
    ap.add_argument("--plan", default=None, help="editorial_plan.json (default <root>/out/decisions_codex/...)")
    ap.add_argument("--source", default=None, help="source video (default from <root>/out/asr/window.json)")
    ap.add_argument("--out-dir", default=None, help="output dir (default <root>/out/export)")
    ap.add_argument("--timeline", choices=["auto", "proposed"], default="proposed",
                    help="which derived cut to export. DEFAULT 'proposed' = apply ALL the AI's editorial "
                         "cuts (retake/duplicate-take removals + speech trims + non-speech). 'auto' = the "
                         "conservative VAD-silence-only cut (AI edits become review markers, not applied)")
    ap.add_argument("--fps", default=None, help='override fps as "num/den" (default: ffprobe the source)')
    ap.add_argument("--which", choices=["fcpxml", "edl", "sections", "all"], default="all")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if args.plan:
        plan_path = args.plan
    else:                              # standalone default: follow the run manifest's provider dir, else probe
        mani = os.path.join(root, "out/pipeline.json")
        ddir = None
        if os.path.exists(mani):
            try:
                ddir = json.load(open(mani, encoding="utf-8")).get("decisions_dir")
            except (json.JSONDecodeError, OSError, ValueError) as e:
                print(f"WARNING: ignoring unreadable manifest {mani}: {e}", file=sys.stderr)
        if not ddir:                   # probe the standalone-decide default AND the codex provider dir
            for cand in ("out/decisions", "out/decisions_codex"):
                if os.path.exists(os.path.join(root, cand, "editorial_plan.json")):
                    ddir = cand
                    break
            ddir = ddir or "out/decisions_codex"
        plan_path = os.path.join(root, ddir, "editorial_plan.json")
    out_dir = args.out_dir or os.path.join(root, "out/export")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(plan_path):
        sys.exit(f"editorial plan not found: {plan_path}\n  run `lazydit decide` first (it writes the plan).")
    plan = json.load(open(plan_path, encoding="utf-8"))
    ctx = TL.load_ctx(root)
    win = json.load(open(os.path.join(root, "out/asr/window.json"), encoding="utf-8"))
    src = args.source or win.get("source_path")
    if not src:
        print("ERROR: no source path (pass --source or set source_path in window.json)", file=sys.stderr)
        return 1
    if not os.path.exists(src):
        print(f"ERROR: source video not found: {src}\n  pass --source or fix source_path in "
              f"{os.path.relpath(os.path.join(root, 'out/asr/window.json'), root)}", file=sys.stderr)
        return 1

    if args.fps:
        n, d = args.fps.split("/") if "/" in args.fps else (args.fps, "1")
        num, den = int(n), int(d)
    else:
        num, den = ffprobe_fps(src)
    asset_dur = ffprobe_duration(src) or win.get("source_duration")
    pw, ph = ffprobe_dimensions(src)                 # None,None -> 1080p fallback (below)
    width, height = (pw or 1920), (ph or 1080)

    if args.timeline == "auto" and plan.get("auto_keep_intervals") is None:
        # DANGEROUS silent fallback: the user asked for the conservative silence-only cut, but the plan
        # carries no auto timeline, so load_keep_intervals returns the PROPOSED one (ALL AI cuts applied).
        print("WARNING: --timeline auto requested but the plan has NO auto_keep_intervals — exporting the "
              "PROPOSED timeline instead (ALL AI cuts APPLIED, not the conservative silence-only cut).",
              file=sys.stderr)

    intervals = load_keep_intervals(plan, plan_path, args.timeline)
    # Drop sub-frame (zero-frame) intervals ONCE, here, so every consumer agrees on the clip set:
    # sections.json's n_clips/kept_intervals, the FCPXML clips, and the EDL events. (write_fcpxml drops
    # them internally too — that becomes a harmless no-op now — but it cannot reach sections.json.)
    intervals = [iv for iv in intervals
                 if frame_of(iv["end"], num, den) - frame_of(iv["start"], num, den) > 0]
    if not intervals:
        print(f"ERROR: no keep-intervals in {plan_path} (timeline={args.timeline})", file=sys.stderr)
        return 1

    sections, unresolved, tl_total = build_sections(plan, ctx, intervals, num, den)
    if unresolved:                                  # surface loudly — these flags get NO Resolve marker
        print(f"  WARNING: {len(unresolved)} review_region(s) had no resolvable id and no start/end — "
              f"NOT exported as markers: {[u.get('reason', '')[:60] for u in unresolved[:5]]}",
              file=sys.stderr)

    if args.which in ("sections", "all"):
        sec_doc = {
            "generated_by": "export_fcpxml.py", "plan": os.path.relpath(plan_path, root),
            "source": src, "source_url": wsl_to_file_url(src),
            "fps": [num, den], "fps_float": round(num / den, 6),
            "window": {"start": win.get("window_start"), "end": win.get("window_end")},
            "timeline": f"{args.timeline}_rough_cut",
            # geometric (un-quantized) cut length = sum of kept-interval seconds. The FCPXML timeline is
            # frame-quantized, so its exact duration can differ by <1 frame per clip — the FCPXML is
            # authoritative for the NLE; this value is for display/inspection.
            "timeline_duration_s": round(tl_total, 3),
            "source_duration_s": asset_dur,
            "n_clips": len(intervals),
            "kept_intervals": [{"start": round(i["start"], 3), "end": round(i["end"], 3)} for i in intervals],
            "sections": sections,
            "unresolved_regions": unresolved,
        }
        _atomic_write_json(os.path.join(out_dir, "sections.json"), sec_doc)

    if args.which in ("fcpxml", "all"):
        tl_total = write_fcpxml(os.path.join(out_dir, "export.fcpxml"), src, intervals, sections,
                                num, den, asset_dur, width, height, args.timeline)
    if args.which in ("edl", "all"):
        write_edl(os.path.join(out_dir, "export.edl"), src, intervals, num, den, args.timeline)

    sev = {}
    for s in sections:
        sev[s["severity"]] = sev.get(s["severity"], 0) + 1
    kept_s = sum(i["end"] - i["start"] for i in intervals)
    print(f"[export] {os.path.relpath(plan_path, root)}  timeline={args.timeline}  fps={num}/{den}")
    print(f"  clips={len(intervals)}  kept={kept_s:.1f}s (~{kept_s/60:.1f}m)  timeline={tl_total:.1f}s")
    print(f"  flags={len(sections)} markers  severity={sev}  unresolved={len(unresolved)}")
    print(f"  -> {os.path.relpath(out_dir, root)}/{{export.fcpxml, sections.json, export.edl}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
