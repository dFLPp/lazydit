#!/usr/bin/env python3
"""
lazydit.pipeline — the shared stage orchestration used by BOTH the CLI (lazydit.cli) and the web studio.

Each step shells out to a stage module (`python -m lazydit.<area>.<module> --root <workspace>`), streaming
every line to an `emit(line)` callback so the web job-runner can show live logs. The CLI and the UI call
these SAME functions, so they can never drift. This module has NO argparse and NO studio dependency — it
is the dependency-free orchestration core (the CLI sits on top; the studio calls it from the side, which
is why neither imports the other at module load).

Low-level subprocess helpers live in `lazydit.proc`; the final-cut assembly lives in `lazydit.render` (both
re-exported here so the CLI and studio see one stable `pipeline.*` surface).

The code ships once as an installed package; a "project" is just a *workspace* directory you point a
stage at with `--root`/`--workspace` (default: $LAZYDIT_ROOT or the current dir). Every stage reads and
writes `<workspace>/out/...`. A small `<workspace>/out/pipeline.json` manifest records src/window/
provider so later steps need no re-specifying.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys

from lazydit import render as _render
from lazydit.proc import _emit_print, _lang_args, _run, _stage

fold_intervals = _render.fold_intervals
render = _render.render

PREP_STEPS = ["ingest", "asr", "segment", "gaps"]
PROVIDER_SHORT = {"codex_cli": "codex", "claude_code_cli": "claude",
                  "manual_json": "manual", "anthropic_api": "api"}


def _run_rc(cmd, emit, env=None):
    """Like proc._run but RETURNS the exit code so a caller can treat a specific code (EXIT_PENDING) as a clean stop."""
    emit("$ " + " ".join(shlex.quote(c) for c in cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, env=env)
    for line in p.stdout:
        emit(line.rstrip("\n"))
    p.wait()
    return p.returncode


def _atomic_write_json(path, obj):
    """Write JSON via a temp sibling + os.replace so a torn write can't leave a half-written file that bricks readers."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ----------------------------- source resolution ---------------------------------------

VIDEO_EXTS = (".mkv", ".mp4", ".mov", ".m4v", ".webm", ".avi", ".ts", ".m2ts", ".flv", ".wmv")


def _natural_key(name):
    """Sort key comparing embedded digit runs NUMERICALLY, so part2 precedes part10 (lexical would not)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name.lower())]


def _list_videos(folder):
    """Video files in a folder, in sequence order (natural sort by filename — works for
    part1/part2/…/part10 or timestamped OBS captures)."""
    fs = [os.path.join(folder, f) for f in os.listdir(folder)
          if f.lower().endswith(VIDEO_EXTS) and os.path.isfile(os.path.join(folder, f))]
    return sorted(fs, key=lambda p: _natural_key(os.path.basename(p)))


def _concat_sources(root, sources, emit):
    """Concatenate sequential videos into ONE source the rest of the pipeline treats as a
    single continuous video. Lossless stream-copy; falls back to re-encode on a format mismatch."""
    out = os.path.join(root, "out", "source.mkv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    listf = os.path.join(root, "out", "_sources.txt")
    with open(listf, "w", encoding="utf-8") as f:
        for s in sources:
            f.write("file '%s'\n" % os.path.abspath(s).replace("'", "'\\''"))
    emit(f"=== concat {len(sources)} videos -> {os.path.relpath(out, root)} ===")
    for s in sources:
        emit(f"  + {os.path.basename(s)}")
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", listf]
    try:
        _run(base + ["-c", "copy", out], emit)
    except RuntimeError:
        emit("  [concat] stream-copy failed (mixed formats?) — re-encoding once…")
        _run(base + ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-c:a", "aac", out], emit)
    return out


def resolve_source(root, src, emit=_emit_print):
    """Turn the import target into ONE source path. Accepts a single file, a folder of
    sequential videos, or a comma/newline-separated list — folders/lists are concatenated in
    order so the project edits them as one continuous video."""
    if isinstance(src, str) and ("," in src or "\n" in src):
        src = [p.strip() for p in src.replace("\n", ",").split(",") if p.strip()]
    if isinstance(src, (list, tuple)):
        srcs = []
        for p in src:
            srcs.extend(_list_videos(p) if os.path.isdir(p) else [p])
    elif isinstance(src, str) and os.path.isdir(src):
        srcs = _list_videos(src)
    else:
        return src                       # single file (ingest errors clearly if it's missing)
    srcs = [s for s in srcs if os.path.exists(s)]
    if not srcs:
        raise RuntimeError(f"no video files found in: {src}")
    return srcs[0] if len(srcs) == 1 else _concat_sources(root, srcs, emit)


# ----------------------------- manifest ------------------------------------------------

def manifest_path(root):
    """Path to a root's out/pipeline.json manifest (records src/window/provider)."""
    return os.path.join(root, "out", "pipeline.json")


def load_manifest(root):
    """Read the root's manifest dict, or {} if none yet. A corrupt/torn manifest is treated as absent (with a warning)."""
    p = manifest_path(root)
    if not os.path.exists(p):
        return {}
    try:
        return json.load(open(p, encoding="utf-8"))
    except (json.JSONDecodeError, OSError, ValueError) as e:
        print(f"WARNING: ignoring unreadable manifest {p}: {e}", file=sys.stderr)
        return {}


def save_manifest(root, **kv):
    """Merge non-None keys into the root's manifest so later steps need no re-specifying (atomic write)."""
    os.makedirs(os.path.join(root, "out"), exist_ok=True)
    m = load_manifest(root)
    m.update({k: v for k, v in kv.items() if v is not None})
    _atomic_write_json(manifest_path(root), m)
    return m


# ----------------------------- prep steps ----------------------------------------------

def step_ingest(root, cfg, emit):
    """Cut the working window out of the source (ingest.py); optional --file-id override."""
    a = ["--src", cfg["src"], "--start", cfg.get("start", 0.0), "--end", cfg.get("end", 0)]
    if cfg.get("file_id"):
        a += ["--file-id", cfg["file_id"]]
    _run(_stage(root, "lazydit.prep.ingest", *a), emit)


def _cuda_lib_path() -> str:
    """Directories with the CUDA runtime libs (pip nvidia-* wheels + the WSL2 driver) so a GPU ASR run
    can dlopen libcublas/libcudnn. ctranslate2's device='auto' SILENTLY falls back to CPU when these are
    not on LD_LIBRARY_PATH — so we always add them and let the GPU be used whenever one exists."""
    import glob
    import sysconfig
    dirs: list[str] = []
    for key in ("purelib", "platlib"):
        sp = sysconfig.get_paths().get(key)
        if sp:
            dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    dirs.append("/usr/lib/wsl/lib")          # libcuda.so.1 on WSL2 (the GPU driver shim)
    return ":".join(dict.fromkeys(d for d in dirs if os.path.isdir(d)))


def step_asr(root, cfg, emit):
    """Transcribe the window (asr.py). ASR auto-uses the GPU when present: the CUDA libs are placed on
    LD_LIBRARY_PATH so ctranslate2's device=auto picks CUDA (default model large-v3) instead of silently
    falling back to CPU. Pass --asr-device cpu / --asr-model to override."""
    a = list(_lang_args(cfg))
    if cfg.get("asr_model"):
        a += ["--model", cfg["asr_model"]]
    if cfg.get("asr_device"):
        a += ["--device", cfg["asr_device"]]
    if cfg.get("asr_vad"):
        a += ["--asr-vad", cfg["asr_vad"]]
    env = dict(os.environ)
    parts = [p for p in (cfg.get("ld_library_path"), _cuda_lib_path(), env.get("LD_LIBRARY_PATH")) if p]
    if parts:
        env["LD_LIBRARY_PATH"] = ":".join(parts)
    _run(_stage(root, "lazydit.prep.asr", *a), emit, env=env)


def step_segment(root, cfg, emit):
    """Group the transcript into editable segments (segment.py)."""
    _run(_stage(root, "lazydit.prep.segment", *_lang_args(cfg)), emit)


def step_gaps(root, cfg, emit):
    """Detect removable gaps/silences (gaps.py)."""
    _run(_stage(root, "lazydit.prep.gaps"), emit)


def prep(root, cfg, emit=_emit_print):
    """Deterministic chain (no LLM): resolve source, record the manifest, then run every PREP_STEP in order."""
    src = resolve_source(root, cfg["src"], emit)     # file | folder | list -> one continuous source
    end = cfg.get("end", 0)                          # 0 = whole video (ingest resolves the sentinel)
    cfg = {**cfg, "src": src, "end": end}
    save_manifest(root, src=src, start=cfg.get("start", 0.0), end=end, lang=cfg.get("lang"))
    for s in PREP_STEPS:
        emit(f"=== {s} ===")
        globals()[f"step_{s}"](root, cfg, emit)
    emit("=== prep done ===")


# ----------------------------- decide (LLM, opt-in) ------------------------------------

def decide(root, cfg, emit=_emit_print):
    """LLM plan pass (opt-in): run decide.py for the chosen provider into its own decisions dir, recorded in
    the manifest. provider/batch_size are forwarded only when explicitly set — else decide.py's defaults+env
    (LLM_PROVIDER/LLM_BATCH) decide, so the two entry points can't drift on the batch size the resume cache id
    embeds. Returns 0, or EXIT_PENDING when the manual provider still owes answers (no plan written; the
    caller must NOT chain into export)."""
    from lazydit.decide.decide import EXIT_PENDING
    # Resolve the provider as decide.py will (explicit > $LLM_PROVIDER > manual_json) only to NAME the dir;
    # the flag itself is passed only when the user set it.
    resolved_prov = cfg.get("provider") or os.environ.get("LLM_PROVIDER") or "manual_json"
    ddir = os.path.join("out", f"decisions_{PROVIDER_SHORT.get(resolved_prov, resolved_prov)}")
    a = ["--out", ddir,
         "--context-prev", str(cfg.get("context_prev", 3)),
         "--context-next", str(cfg.get("context_next", 3)),
         "--chapter-mode", cfg.get("chapter_mode", "both"),
         "--nonspeech-cut-max", str(cfg.get("nonspeech_cut_max", 2.0)),
         "--nonspeech-min-gap", str(cfg.get("nonspeech_min_gap", 0.5))]
    if cfg.get("provider"):                    # else decide.py's LLM_PROVIDER/default wins
        a += ["--llm-provider", cfg["provider"]]
    if cfg.get("batch_size") is not None:      # else decide.py's LLM_BATCH/default wins
        a += ["--batch-size", str(cfg["batch_size"])]
    if cfg.get("chapters"):
        a += ["--chapters", cfg["chapters"]]
    if cfg.get("no_resume"):
        a += ["--no-resume"]
    env = dict(os.environ)
    if cfg.get("claude_args"):
        env["CLAUDE_CODE_ARGS"] = cfg["claude_args"]
    emit(f"=== decide ({resolved_prov}, batch {cfg.get('batch_size') or 'default'}, "
         f"chapters {cfg.get('chapter_mode', 'both')}) ===")
    rc = _run_rc(_stage(root, "lazydit.decide.decide", *a), emit, env=env)
    if rc == EXIT_PENDING:
        emit("=== decide PENDING: provider answers not in yet — stopping before export (no plan "
             "written; paste the pending replies and re-run `lazydit decide`) ===")
        return EXIT_PENDING
    if rc != 0:
        raise RuntimeError(f"`decide` exited {rc}")
    save_manifest(root, provider=resolved_prov, decisions_dir=ddir)
    emit("=== decide done ===")
    return 0


# ----------------------------- export --------------------------------------------------

def export(root, cfg=None, emit=_emit_print):
    """Write the Resolve export + sections.json (lazydit.export.fcpxml) from the LLM editorial plan.
    Export needs a plan, so error clearly (not cryptically) if `decide` hasn't produced one yet."""
    m = load_manifest(root)
    ddir = (cfg or {}).get("decisions_dir") or m.get("decisions_dir")
    if not ddir:                       # probe the standalone-decide default AND the codex provider dir
        for cand in ("out/decisions", "out/decisions_codex"):
            if os.path.exists(os.path.join(root, cand, "editorial_plan.json")):
                ddir = cand
                break
        ddir = ddir or "out/decisions_codex"
    plan = os.path.join(root, ddir, "editorial_plan.json")
    if not os.path.exists(plan):
        raise RuntimeError("no editorial plan yet — run `lazydit decide` (Setup ▸ AI decisions) first, then Export")
    # DEFAULT 'proposed' = apply ALL the AI's editorial cuts (retakes + speech trims + non-speech);
    # 'auto' (opt-in) = the conservative VAD-silence-only cut with AI edits left as review markers.
    tl = (cfg or {}).get("timeline") or "proposed"
    emit(f"=== export (timeline={tl}) ===")
    _run(_stage(root, "lazydit.export.fcpxml", "--plan", plan, "--timeline", tl), emit)
    emit("=== export done ===")


# ----------------------------- status --------------------------------------------------

def status(root):
    """Which artifacts exist (drives the dashboard)."""
    def has(*p):
        return os.path.exists(os.path.join(root, *p))
    m = load_manifest(root)
    ddir = m.get("decisions_dir", "out/decisions_codex")
    st = {
        "root": root, "manifest": m,
        "ingested": has("out/asr/window.json"),
        "transcribed": has("out/asr/transcript.json"),
        "segmented": has("out/segment/segments.json"),
        "vad": has("out/asr/vad.json"),
        "planned": has(ddir, "editorial_plan.json"),
        "exported": has("out/export/sections.json"),
        "rendered": has("out/export/final.mp4"),
    }
    if st["exported"]:
        sp = os.path.join(root, "out/export/sections.json")   # torn file must NOT 500 status/picker
        try:
            sd = json.load(open(sp, encoding="utf-8"))
            st["n_flags"] = len(sd.get("sections", []))
            st["n_clips"] = len(sd.get("kept_intervals", []))
            st["timeline_s"] = sd.get("timeline_duration_s")
        except (json.JSONDecodeError, OSError, ValueError) as e:
            st["n_flags"] = st["n_clips"] = None       # keep exported True; counts unknown
            print(f"WARNING: could not parse {sp}: {e}", file=sys.stderr)
    return st
