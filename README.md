<h1 align="center">lazydit</h1>

<p align="center">
  <b>AI-assisted, review-first video cut editor.</b><br>
  Turn a long raw screen/voice recording into a tight edit — <i>without trusting the AI to finish the cut.</i>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-yellow.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue.svg">
  <img alt="Requires ffmpeg" src="https://img.shields.io/badge/requires-ffmpeg-blueviolet.svg">
  <img alt="AI optional / offline-first" src="https://img.shields.io/badge/AI-optional%20%C2%B7%20offline--first-success.svg">
  <a href="#contributing"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg"></a>
</p>

<!-- For the strongest first impression, drop a studio screenshot or GIF here:
<p align="center"><img src="docs/studio.png" alt="The lazydit studio" width="840"></p> -->

An offline pipeline finds retakes, proposes an editorial cut (retake removals + speech trims +
non-speech), and — by default — **applies it**, with every judgment call left as a *review flag*
instead of a silent guess. You finish the edit in a local web **studio** (jump flag-to-flag,
accept/reject, trim on a timeline) and render the final `.mp4`, or hand it to **DaVinci Resolve**. Want
the AI's cuts left as review-only markers instead of applied? `--timeline auto` gives the older,
conservative silence-only cut.

**The loop:** `raw video → prep → (optional AI pass) → export → review & finish in the studio → render`.

> **What it is / isn't.** A single-track *cut* editor: scrub, zoom, seek, trim, delete/restore,
> flag-decide, render. **Not** a full NLE — no multitrack, transitions, color, or audio mixing. The AI
> does the boring, safe trimming and points at every real decision; you make the calls.

## ✨ Features

- 🎬 **AI cuts applied, every judgment call flagged** — the AI's retake removals + speech trims +
  non-speech cuts are applied by default, and every one of them is *flagged* for review instead of
  silently trusted. Want a hands-off pass first? `--timeline auto` falls back to the old
  silence-only auto-cut with the AI's edits left as review markers.
- 🔌 **AI is optional** — the full prep + studio runs offline with no LLM; the slow, subscription-bound
  `decide` step is opt-in and never auto-runs, so a plain prep can't burn your quota.
- 🖥️ **One-screen studio** — a local web NLE: scrub, zoom, seek, trim on a canvas timeline,
  accept/reject flags, render to `.mp4`. No tabs.
- 🗂️ **Multiple projects** — import several videos as separate projects and switch between them from
  the studio top bar, each with its own isolated cut. No server restart.
- 🧰 **One interface, two front-ends** — the CLI and the web UI call the *exact same* orchestrator, so
  they can never drift.
- 🎞️ **DaVinci Resolve handoff** — export FCPXML/EDL with every review flag as a jump-to marker.
- 🗣️ **Language-aware** — segmentation uses a per-language discourse-marker lexicon in config; the LLM
  reads the transcript directly for disfluencies, so it's not tied to any one language.
- 🔒 **Local & private** — runs on localhost, no auth, ships no video data.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Quickstart](#quickstart)
- [The pipeline (CLI and web)](#the-pipeline-cli-and-web)
- [The studio](#the-studio)
- [Finishing in DaVinci Resolve](#finishing-in-davinci-resolve)
- [Outputs](#outputs)
- [How it works](#how-it-works)
- [Scope and limitations](#scope-and-limitations)
- [Contributing](#contributing)
- [License](#license)

## Requirements

- **Python 3.12** (see `.python-version`). Core deps (`numpy`, `faster-whisper`, `ctranslate2`) and
  optional extras (`anthropic` API provider, CUDA GPU ASR) are declared in `pyproject.toml`.
- **ffmpeg + ffprobe** on `PATH` (tested with 6.1).
- For the **AI decisions** step only: a logged-in `codex` CLI or `claude` CLI (subscription), or an
  `ANTHROPIC_API_KEY`. Everything else runs offline, with no LLM.

## Install

```bash
git clone https://github.com/dFLPp/lazydit && cd lazydit
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # core deps + the `lazydit` command
```

Optional extras:

```bash
pip install -e ".[api]"     # Anthropic API provider for `decide`
pip install -e ".[gpu]"     # GPU-accelerated ASR (CUDA 12)
```

This puts a **`lazydit`** command on your `PATH` — the console script for the `lazydit.cli` orchestrator that
the CLI and the web studio both call. The code installs as one package (`lazydit.*`); a **project is any
workspace folder** you point a command at, so nothing is ever copied per-project.

For agent shells or quick local work from a fresh checkout, the repo also ships a small launcher:

```bash
./lazydit --help
./lazydit status
./lazydit render --workspace ~/edits/talk1

# Optional: make bare `lazydit ...` work in the current shell without activating the venv.
export PATH="$PWD:$PATH"
lazydit --help
```

The launcher prefers `.venv/bin/python` when it exists, falls back to `python3`, and adds `src/` to
`PYTHONPATH`, so it works even before an editable install has refreshed the console script.

## Quickstart

```bash
# Pick a workspace folder for this project — its data lives in <workspace>/out/.
# Every command takes --workspace DIR (alias --root); it defaults to the current dir,
# so you can also just `cd` into the folder and drop the flag.

# 1. Prep a source video (deterministic, no LLM, can't hit any usage limit). Defaults to the WHOLE
#    video; pass --start/--end to bound a window instead (e.g. --end 1020 for the first 17 min).
lazydit prep --workspace ~/edits/talk1 --src "/path/to/recording.mkv"

# 2. (optional) Let an LLM find retakes + propose the editorial cut + review flags.
#    Segments are grouped into CHAPTERS (a take + its re-records, even far apart / across concatenated
#    files) and compared; drop a chapters.json in the workspace to declare them, else they're discovered.
lazydit decide --workspace ~/edits/talk1 --provider codex_cli --batch-size 10

# 3. Build the studio's input (rough cut + flags)
lazydit export --workspace ~/edits/talk1

# 4. Open the studio and finish the edit in your browser
lazydit serve --workspace ~/edits/talk1   # -> open http://localhost:8000/
```

You can also drive steps 2–3 and the render from inside the studio — same code either way.

`prep` writes `<workspace>/out/asr/` (incl. `vad.json`), `out/segment/`, `out/signals/gap_candidates.json`. `decide` writes
`out/decisions_<provider>/{editorial_plan.json, chapters.json}`. `export` writes
`out/export/{export.fcpxml, sections.json, export.edl}`. The studio reads those and writes your
`out/export/decisions.json` + `final.mp4`.

## The pipeline (CLI and web)

Every action goes through one orchestrator (`lazydit.cli`), so the CLI **and** the web UI run the exact
same code. The web studio (`lazydit.studio.server`) imports the orchestrator and calls the same step
functions in-process, streaming their logs to your browser. Each stage runs as `python -m
lazydit.<area>.<module> --root <workspace>`, so the code never touches the workspace except via `out/`.

| command | what it does |
|---|---|
| `lazydit prep --src V --start S --end E` | the deterministic chain: ingest → asr (+ Silero VAD) → segment → gaps. **No LLM, no limits.** |
| `lazydit decide --provider P --batch-size N` | LLM plan pass (opt-in): groups segments into chapters (manual `--chapters FILE` + LLM discovery, set with `--chapter-mode {both,manual,auto}`), compares the takes in each chapter, and removes the worse one citing the better. Providers: `codex_cli`, `claude_code_cli`, `manual_json`, `anthropic_api`. Resumes from finished batches automatically (`--no-resume` to force a fresh run). |
| `lazydit export --timeline {proposed,auto}` | write the studio/Resolve export from the plan. `proposed` (**default**) applies ALL the AI's cuts (retakes + speech trims + non-speech); `auto` is the conservative silence-only cut, with the AI's edits left as review markers instead |
| `lazydit render` | fold your decisions → ffmpeg → `out/export/final.mp4` — renders whichever timeline the last `export` wrote (no separate `--timeline` flag of its own) |
| `lazydit run --src V … --provider P --timeline {proposed,auto}` | full chain incl. `decide`; `--timeline` is forwarded to the `export` step (same default: `proposed`) |
| `lazydit serve [--port 8000]` | launch the web studio |
| `lazydit status` | print which stages are done (JSON) |

Common flags: `--workspace DIR` (alias `--root`) — the project folder; stages read/write `<DIR>/out/`
(default: `$LAZYDIT_ROOT` or the current dir). `--start/--end` (window in source seconds; both default to
`0`, i.e. the **whole video** — pass `--end` to bound a shorter window),
`prep --asr-device cpu` / `--asr-model medium` (ASR tuning; ASR auto-uses the GPU when present).

> **LAN exposure.** The studio has no authentication. It binds loopback by default; binding outside
> loopback now requires an explicit `--allow-unsafe-host`, for example
> `lazydit serve --host 0.0.0.0 --allow-unsafe-host`, and should only be used on a trusted network.

> **Heads-up on `decide`.** The LLM pass is the slow, subscription-bound step (it can run a long time
> and exhaust a 5-hour Claude limit). In the studio it runs **only** when you click *Run AI decisions* —
> a plain Prep can never burn your quota. Interrupted? Run it again; it picks up from the last finished
> batch.

## The studio

`lazydit serve` → **http://localhost:8000/**. One workspace, no tabs — top bar, a left rail that swaps the
side panel, the video in the middle, the selected flag on the right, and the timeline along the bottom.

**Top bar** — the **project switcher** (`＋ New` creates a project at any **workspace folder** you name,
optionally importing a video; the dropdown's **Open folder…** opens any directory and switches between
open workspaces with no server restart), the active project's folder, plus the two things you do at the end:
- **Export** — write the studio/Resolve files (`export.fcpxml`, `sections.json`, `export.edl`).
- **Render ▸** — build the final `.mp4` from your decisions.

A status chip shows whatever job is running.

**Left rail** — switches the side panel:
- **Flags** — the AI's review-flag list (your main surface), color-coded by severity — `CUT?` (the AI
  wanted to remove something), `TRIM`, `REVIEW` — with a running progress count.
- **Setup** — `I` *Prep a video* (paste a source path, set start/end, *Run prep* — deterministic and
  safe) and `II` *AI decisions* (pick provider + batch size, *Run AI decisions* — the only step that
  touches your LLM subscription).
- **Render** — your cut summary, **Export final (Resolve EDL/FCPXML)**, and a button to open the
  rendered `.mp4` once it exists.
- **Status** — per-stage progress (ingest → … → render) and **Build player proxy**.

**Center stage** — the video preview (empty until you build a proxy; see *First run* below).

**Right inspector** — the selected flag: its source range, the AI's reason, **Cut / Keep / Unsure**
(keys `1` / `2` / `3`), and a free-text note. Everything auto-saves to `out/export/decisions.json`.

**Bottom timeline** (single track) — kept clips, removed gaps (dimmed), flag ticks, and a playhead
synced to the video. **Wheel** = zoom · **drag the background** = pan · **click** = seek + select ·
**drag a clip edge** = trim. *Cut clip* (`x`) ripple-deletes the selected clip; *Restore gap* (`u`)
puts a removed gap back. The timeline always shows your *current* cut as you edit.

**Keyboard:** `n`/`p` next/prev flag · `1`/`2`/`3` cut/keep/unsure · `space` play/pause ·
`[` / `]` seek ±2s · `x` cut clip · `u` restore gap. Plus a 1×–4× speed selector.

> **First run.** Browsers can't play H.264-in-MKV, so the stage stays empty until you build a one-time
> `proxy.mp4` — **Status → Build player proxy** (an `ffmpeg -c copy` container remux, *not* a
> re-encode; ~1–2 min for a 2.5h file). Want it smaller/smoother? `serve --proxy-scale 720`.

**A typical session:** Setup → *Run prep* (→ optionally *Run AI decisions*) → top-bar **Export** →
**Status → Build player proxy** → **Flags** to review each call → top-bar **Render** (or
**Render → Export final** to finish in Resolve).

## Finishing in DaVinci Resolve

Every `export` round drops Resolve-ready files in `out/export/`:

- `export.fcpxml` — the cut Resolve timeline (the `proposed` AI-applied cut by default, or the
  conservative `auto` silence-only cut with `--timeline auto`) **with every review flag as a jump-to
  marker**. In Resolve: *File → Import → Timeline → Import AAF, EDL, XML…*
- `export.edl` — cut-only fallback (no markers), if Resolve is fussy about the FCPXML.
- `sections.json` — the machine-readable flag list (also the studio's data contract).

If Resolve won't relink the `.mkv`, do a one-time lossless container swap and relink to the `.mov`:

```bash
ffmpeg -i "input.mkv" -c copy "input.mov"
```

## Outputs

```
out/
  asr/         window.json, window.wav, transcript.json, vad.json (Silero speech/silence)
  segment/     beats.json, segments.json
  signals/     gap_candidates.json (inter-segment gaps, derived from the VAD)
  decisions_<provider>/  editorial_plan.json, chapters.json, derived_keep_intervals.json
  export/      export.fcpxml, export.edl, sections.json     (the studio's input)
               decisions.json                               (your cut/keep/trim decisions)
               final.mp4 / final.fcpxml / final.edl         (your finished edit)
  pipeline.json   run manifest (src/window/provider)
```

Every project is its **own workspace folder** with this `out/` tree — anywhere on disk, chosen per
project. The code is installed once as the `lazydit` package and never copied into a workspace.

## How it works

The code is a single installed package under `src/lazydit/`, grouped by concern:

| area | modules |
|---|---|
| **prep** (deterministic) | `lazydit.prep.*` — `ingest` · `asr` (faster-whisper + Silero VAD) · `segment` · `gaps` |
| **decide** (LLM) | `lazydit.decide.chapters` groups segments into chapters (manual declaration + LLM discovery — a take and its re-records, even far apart) → `lazydit.decide.decide` shows the model each chapter's takes (full word-timestamped transcripts) and removes the worse take / trims false starts as word-id ranges, citing the counterpart → `lazydit.decide.adapters` (codex / claude / anthropic / manual) → `lazydit.decide.policy` (VAD-geometric: silence auto-applies, every speech cut is review) → `lazydit.decide.plan` (timeline math: `merge`/`subtract`, `derive_timelines`); prompts/schema in `lazydit.decide.prompts` |
| **export** | `lazydit.export.fcpxml` — plan → `<workspace>/out/export/{export.fcpxml, sections.json, export.edl}` |
| **studio** | `lazydit.cli` (orchestrator + CLI) · `lazydit.studio.server` (stdlib server + `jobs`/`projects`/`proxy`) · `lazydit/studio/index.html` (single-screen NLE shell + canvas timeline) |
| **core** | `lazydit.core.schemas` (types) · `lazydit.core.language_profile` (+ `lazydit/core/config/languages/`) · `lazydit.core.workspace` (the `--root`/`--workspace` resolver) |
| **evaluation** | `lazydit.eval.evaluate` / `lazydit.eval.plan` — scoring harness (supply your own `fixture/` + `sample/`; never read by the studio/decide path) |

The policy layer is intentionally conservative — only `safe_to_auto_apply` cuts (silence/dead-air) are
auto-applied at the policy level; every speech-touching cut is `review_required`. But the **default
exported timeline** (`--timeline proposed`) applies the AI's full proposed cut anyway (retake removals +
speech trims + non-speech) with those review flags carried along as markers, not gates — pass
`--timeline auto` to export/render only the silence-only cut and leave the AI's edits unapplied for
manual review instead.

> **Note:** this repo ships **no source-video data**. Pipeline outputs (`out/`), evaluation fixtures
> (`fixture/`, `sample/`), and the private dev log (`repo_state.md`) are gitignored — generate or
> supply your own. Point the pipeline at your video with `--src` (or the `LAZYDIT_SRC` env var).

## Scope and limitations

- **Single-track cut editing only** — no transitions/effects/color/audio mixing. By design.
- **Multiple projects, one server.** A project is any workspace folder; `＋ New` creates one and
  **Open folder…** opens any directory, switching between them from the top bar (no restart). Jobs
  still run one at a time.
- **The AI is a first pass, not a finisher.** Verify the flags against the video — that's the whole
  point of the review step.
- **Localhost only.** No auth; not meant to be exposed to a network.

## Contributing

Issues and pull requests are welcome. To get set up:

```bash
git clone https://github.com/dFLPp/lazydit && cd lazydit
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[api]"          # editable install with the API extra
lazydit status                      # sanity check
```

The CLI and the web studio share one orchestrator (`lazydit.cli`) — keep new behavior there so the two
front-ends never drift. The deterministic `prep` chain must stay LLM-free. Please don't commit any
video-derived data (`out/`, `fixture/`, `sample/`); they're gitignored for a reason.

## License

[MIT](LICENSE) © dFLPp
