# lazydit — project notes for Claude

## ⚠️ ASR must run on the GPU when one is available — never silently use CPU
When a CUDA-capable NVIDIA GPU is present (`ctranslate2.get_cuda_device_count() >= 1`), ASR
(faster-whisper) **must** run on it. Do **not** default to CPU or downgrade to a smaller model
"to be safe".

- **GPU dependencies** (`.[gpu]`: `ctranslate2`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`):
  `pip install -e ".[gpu]"`.
- **The one gotcha:** the pip CUDA libs (`libcublas.so.12`, `libcudnn.so.*`) must be on
  `LD_LIBRARY_PATH`, or ctranslate2 silently falls back to CPU. `lazydit prep` now does this automatically
  (`pipeline._cuda_lib_path()` adds `site-packages/nvidia/*/lib` + `/usr/lib/wsl/lib`). For a **manual** asr
  run, export it first:
  ```bash
  NVLIB=$(.venv/bin/python -c "import glob,sysconfig,os;print(':'.join(glob.glob(os.path.join(sysconfig.get_paths()['purelib'],'nvidia','*','lib'))))")
  LD_LIBRARY_PATH="$NVLIB:/usr/lib/wsl/lib:$LD_LIBRARY_PATH" .venv/bin/python -m lazydit.prep.asr --root WS
  ```
- **Default model is `large-v3`** — keep it. Only downgrade if the GPU is genuinely absent.
- **Verify** after any prep: `out/asr/asr_report.md` must say `device | cuda` (not `cpu`,
  not "fell back").

## Data / repo hygiene
- Repo is **public-bound**: never commit video-derived data (`out/`, the source `.mkv`, fixtures).
- Agent-friendly CLI: from the repo root, use `./lazydit --help`, `./lazydit status`, `./lazydit render`, etc.
  If you want bare `lazydit ...` in a shell, run `export PATH="$PWD:$PATH"` once. The launcher prefers
  `.venv/bin/python` and falls back to `python3`, while injecting `src/` into `PYTHONPATH`.
- Live pipeline = the **EditorialPlan** path (`decide --emit-plan` is gone; plan is the only pass).
- **Export/render DEFAULT to the `proposed` timeline** — i.e. the AI's editorial cuts (retake/duplicate-take
  removals + speech trims + non-speech) ARE applied in `out/export/{export.fcpxml,final.mp4}`. The dual
  timeline still exists in the plan: `lazydit export --timeline auto` (or `lazydit run --timeline auto`) gives the
  conservative VAD-silence-only cut with the AI edits left as review markers instead. The policy layer is
  unchanged — `safe_to_auto_apply` is still silence-only; only the DEFAULT exported timeline changed.
- `decide` is **chapter-based retake detection**: `decide/chapters.py` groups segments into chapters
  (a take + its re-records, even far apart on the concatenated timeline) from a manual
  `<root>/chapters.json` (declared time `ranges`/`segment_ids`, authoritative) + an LLM discovery pass
  (`--chapter-mode {both,manual,auto}`); per chapter the model keeps the best take and removes the
  worse, citing the counterpart in `referenced_ids`. Every review-required removal is synthesized into
  a `review_region` so export carries it as a Resolve marker. Non-local re-records that would leave the
  cut out of narrative order are FLAGGED for manual reorder (the pipeline is cut-only / time-ordered —
  auto-reorder is intentionally out of scope). Tune within-chapter sub-batching with `--batch-size`
  (max segs/call) + `--context-prev/--context-next` (overlap when a chapter is split).

## Code layout (kept small + cohesive — no source file over ~300 lines)
- `cli.py` is JUST argparse + dispatch; the shared stage orchestration lives in **`lazydit.pipeline`**. The
  studio imports `pipeline` (not `cli`), so there is no cli↔studio import cycle. Low-level subprocess
  helpers are in `lazydit.proc`; the final-cut ffmpeg assembly in `lazydit.render`.
- Each stage keeps a thin entry module that re-exports from focused siblings (so existing import paths
  and `python -m lazydit.<area>.<module>` entry points are unchanged):
  `prep/asr.py` → `asr_backend` + `vad` + `asr_report`; `prep/segment.py` → `segmentation` +
  `segment_report`; `decide/decide.py` → `transcript` + `resolve` + `nonspeech` + `review` + `report` +
  `batch`; `export/fcpxml.py` → `timecode` (frame math) + `sections` (plan→flags); `studio/server.py` →
  `http_util` (HTTP plumbing) + `export_final`; `eval/metrics.py` → `interval_metrics` +
  `boundary_metrics`; `eval/evaluate.py` → `scoring` + `report`.
- The rest of the package, by area: `decide/adapters/` — pluggable LLM providers behind one
  `base.LLMAdapter` (resume cache + validation): `manual_json` / `claude_code_cli` / `codex_cli` /
  `anthropic_api`. `decide/chapters.py` (chapter/retake grouping) · `decide/plan.py` (dual-timeline
  derivation) · `decide/policy.py` (VAD-geometric auto-apply policy) · `decide/prompts.py`
  (prompts + schema). `core/schemas.py` (types) · `core/timeline.py` (interval algebra) ·
  `core/workspace.py` (the `--root`/`--workspace` resolver) · `core/language_profile.py` +
  `core/config/languages/` (per-language discourse-marker lexicons). `studio/projects.py`
  (multi-workspace state) · `studio/jobs.py` (background job runner) · `studio/proxy.py`
  (browser-playable proxy remux) · `studio/export_final.py` (interchange re-emit). `eval/plan.py`
  (LIVE scorer) · `eval/scoring.py` + `eval/schemas.py` (shared grading thresholds).
- Layering: the shared timeline primitives (interval algebra, the `load_ctx` loader, span/action
  resolvers) live in **`lazydit.core.timeline`**; `decide/plan.py` re-exports them (so `PL.merge` / `PL.load_ctx`
  / `PL._span_interval` still resolve) and owns the plan-specific DERIVATION. `export` + `render` import
  `core.timeline`, **not `decide`** — so there is no inverted export→decide dependency. Shared eval grading
  thresholds live once in `eval/schemas.py` (imported by both `eval/scoring.py` and `eval/plan.py`).
- `eval/plan.py` is the LIVE timeline scorer (keep-intervals + review_regions); `eval/evaluate.py` is the
  LEGACY per-segment scorer. Unit suite: stdlib-only `tests/test_*.py`, run via `tests/run.py`
  (`run_checks.sh` runs it first, before the fixture-dependent harness meta-test).
- The studio binds **127.0.0.1 by default**; LAN exposure has NO auth and now requires both
  `./lazydit serve --host 0.0.0.0 --allow-unsafe-host` and a trusted network. The `/api/proxy` media path
  is validated + ffmpeg gets `-protocol_whitelist file`, and `/api/decide` does NOT accept
  `claude_args` from the HTTP body.
