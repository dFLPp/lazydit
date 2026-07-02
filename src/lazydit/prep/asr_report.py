#!/usr/bin/env python3
"""asr_report.py — the ASR stage's human-validation report (sanity-check only; NEVER read by any
decision logic). Builds out/asr/asr_report.md from the finished transcript, plus an honest failure
report listing every attempt when no transcript could be produced."""
from __future__ import annotations

import os
import statistics


def mmss(t: float) -> str:
    """Format seconds as m:ss (clamped at 0) for human-readable timestamps."""
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def pick_excerpt_regions(chunks, low_conf_chunks, k_lowconf=3, k_pause=2):
    """Choose transcript-excerpt regions FROM THE DATA (no hardcoded timestamps), for human
    sanity-checking only. Surfaces the worst low-confidence chunks, the longest inter-chunk pauses
    (likely silence/scene boundaries), and start/middle/end coverage samples. Returns a sorted,
    de-duplicated list of (start, end, label) in source time."""
    regions = []
    for c in sorted(low_conf_chunks, key=lambda c: c["avg_logprob"])[:k_lowconf]:
        regions.append((c["start"], c["end"],
                        f"low-confidence (logprob {c['avg_logprob']}, no_speech {c['no_speech_prob']})"))
    gaps = sorted(({"a": chunks[i - 1]["end"], "b": chunks[i]["start"],
                    "gap": chunks[i]["start"] - chunks[i - 1]["end"]} for i in range(1, len(chunks))),
                  key=lambda g: -g["gap"])[:k_pause]
    for g in gaps:
        if g["gap"] >= 0.5:
            regions.append((max(0.0, g["a"] - 0.5), g["b"] + 0.5,
                            f"long pause ({g['gap']:.1f}s between speech)"))
    if chunks:
        for label, c in (("sample (start)", chunks[0]), ("sample (middle)", chunks[len(chunks) // 2]),
                         ("sample (end)", chunks[-1])):
            regions.append((c["start"], c["end"], label))
    seen, out = set(), []
    for a, b, lab in sorted(regions, key=lambda r: r[0]):
        key = (round(a, 1), round(b, 1))
        if key not in seen:
            seen.add(key)
            out.append((a, b, lab))
    return out


def write_failure_report(out_dir: str, meta: dict, err: str, attempts: list[dict]):
    """Write an honest 'no transcript produced' report listing every failed attempt."""
    os.makedirs(out_dir, exist_ok=True)
    L = ["# ASR Report — ❌ FAILED", "",
         f"Window: {mmss(meta.get('window_start', 0))}-{mmss(meta.get('window_end', 0))} "
         f"of `{meta.get('source_path','?')}`", "",
         f"**Error:** {err}", "", "## Attempts", ""]
    for a in attempts:
        L.append(f"- {a.get('device')}/{a.get('model')}/{a.get('compute')} "
                 f"@ {a.get('stage')}: {a.get('error')}")
    L += ["", "_No transcript produced. This is an honest failure, not success._"]
    open(os.path.join(out_dir, "asr_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def write_success_report(out_dir: str, transcript: dict, fellback: bool):
    """Render out/asr/asr_report.md from the finished transcript dict: backend table, quantity/quality
    signals, fallbacks taken, obvious low-confidence regions, and data-selected transcript excerpts.
    Everything is derived from `transcript` so this stays a pure formatter. Human sanity-check only."""
    asr = transcript["asr"]
    used_model, used_device, used_compute = asr["model"], asr["device"], asr["compute_type"]
    attempts = asr["fallbacks"]
    runtime = asr["runtime_s"]
    have_word_ts = asr["word_timestamps"]
    words, chunks = transcript["words"], transcript["chunks"]
    win_start, win_end = transcript["window_start"], transcript["window_end"]
    window_seconds = max(1e-9, win_end - win_start)
    speech_seconds = sum(c["end"] - c["start"] for c in chunks)
    coverage = speech_seconds / window_seconds
    word_confs = [w["conf"] for w in words if w["conf"] is not None]
    med_conf = round(statistics.median(word_confs), 3) if word_confs else None
    low_conf_words = [w for w in words if w["conf"] is not None and w["conf"] < 0.4]
    low_conf_chunks = [c for c in chunks if c["avg_logprob"] < -1.0 or c["no_speech_prob"] > 0.5]

    L = ["# ASR Report (human validation only)", ""]
    L += [f"> Window **{mmss(win_start)}-{mmss(win_end)}** of `{transcript['source_path']}`. "
          "This report is for sanity-checking timestamp/transcript quality — it is NOT used by any decision logic.", ""]
    L += ["## Backend", "", "| field | value |", "| --- | --- |",
          "| backend | faster-whisper (CTranslate2) |",
          f"| model | `{used_model}` |", f"| device | `{used_device}` |",
          f"| compute type | `{used_compute}` |",
          f"| language | `{asr['language']}` (detect prob {asr['language_probability']}) |",
          f"| word-level timestamps | {have_word_ts} |",
          "| forced alignment (wav2vec2) | False (faster-whisper DTW word times) |",
          f"| VAD filter | {asr['vad_filter']} |",
          f"| fell back from requested | {fellback} ({len(attempts)} failed attempt(s)) |",
          f"| rough runtime | {round(runtime,1)} s for {round(window_seconds,1)} s audio "
          f"({window_seconds/max(runtime,1e-9):.2f}x realtime) |", ""]
    L += ["## Quantity & quality signals", "", "| metric | value |", "| --- | --- |",
          f"| words detected | {len(words)} |",
          f"| ASR chunks | {len(chunks)} |",
          f"| detected speech coverage | {coverage:.0%} ({speech_seconds:.0f}s of {window_seconds:.0f}s) |",
          f"| median word confidence | {med_conf} |",
          f"| low-confidence words (<0.40) | {len(low_conf_words)} |",
          f"| low-confidence chunks (avg_logprob<-1.0 or no_speech>0.5) | {len(low_conf_chunks)} |", ""]
    if attempts:
        L += ["## Fallbacks taken", ""]
        L += [f"- {a['device']}/{a['model']}/{a['compute']} @ {a['stage']}: {a['error']}" for a in attempts]
        L += [""]
    if low_conf_chunks:
        L += ["## Obvious low-confidence regions", ""]
        for c in low_conf_chunks[:25]:
            L += [f"- `{mmss(c['start'])}-{mmss(c['end'])}` (logprob {c['avg_logprob']}, "
                  f"no_speech {c['no_speech_prob']}): {c['text'][:90]}"]
        L += [""]

    excerpt_regions = pick_excerpt_regions(chunks, low_conf_chunks)
    L += ["## Transcript excerpts (human sanity check)", "",
          "_Auto-selected regions (worst confidence / longest pauses / coverage samples) — words whose "
          "[start,end] intersect each source-time region, in source time. Not used by any decision logic._", ""]
    for a, b, label in excerpt_regions:
        ws = [w for w in words if w["end"] > a and w["start"] < b]
        L += [f"### {label}  (`{mmss(a)}-{mmss(b)}`)"]
        if not ws:
            L += ["", "_(no words detected in this region — likely silence/non-speech)_", ""]
            continue
        text = " ".join(w["text"] for w in ws)
        first, last = ws[0], ws[-1]
        L += ["", f"`{mmss(first['start'])}` → `{mmss(last['end'])}`, {len(ws)} words  ", f"> {text}", ""]

    L += ["---",
          "_Producing this file is not success. Success = the transcript is usable enough for later "
          "segmentation and decisions. Review the excerpts and coverage before approving._"]
    open(os.path.join(out_dir, "asr_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
