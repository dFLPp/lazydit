#!/usr/bin/env python3
"""segmentation.py — the pure beat/segment builders for the prep stage.

Turns word-level ASR output into pause-bounded BEATS and idea-unit SEGMENTS. Deterministic, stdlib-only,
and makes NO keep/remove decisions (that is the decision layer's job). The discourse-marker lexicon is a
PARAMETER (the language profile supplies it), so segmentation stays language-agnostic with no globals.
The stage entry point + report live in `segment` / `segment_report`."""
from __future__ import annotations

import re

# --- tunables (one place) -------------------------------------------------------
BEAT_PAUSE = 0.30         # gap (s) that ends a beat (a real hesitation pause)
LONG_BEAT_SPLIT = 8.0     # only split a pause-free run on a sentence end past this length
SEG_LONG_PAUSE = 1.20     # gap (s) that always ends a segment (hard boundary)
SEG_MED_PAUSE = 0.60      # gap (s) that ends a segment IF the prior sentence completed
MARKER_MIN_GAP = 0.35     # min gap (s) for a discourse marker to count as a boundary
TINY_SEG = 1.5            # segments shorter than this are flagged (review)
HUGE_SEG = 90.0           # segments longer than this are flagged (review)
LOWCONF_MEAN = 0.60       # mean word-confidence below this flags a low-confidence unit
NONSPEECH_MAXDUR = 0.80   # short + low-word + low-conf + silence-bounded -> non-speech suspect
QUIET_MEAN_RMS = 0.20     # mean relative loudness below this flags a quiet/low-energy delivery

SENT_END = (".", "?", "!", "…")


def norm(tok: str) -> str:
    """Lowercase a token and strip everything but letters/digits (accents kept)."""
    return re.sub(r"[^0-9a-zà-ÿ]", "", tok.lower())


def ends_sentence(text: str) -> bool:
    """True if text ends with sentence-final punctuation, ignoring trailing quotes/brackets."""
    t = text.rstrip("\"'’”)").rstrip()
    return t.endswith(SENT_END)


def leading_marker(words: list[dict], markers: set[str]) -> str | None:
    """Return the longest discourse marker (1-3 words) from `markers` opening this beat, else None."""
    toks = [norm(w["text"]) for w in words[:3] if norm(w["text"])]
    for n in (3, 2, 1):
        cand = " ".join(toks[:n])
        if cand in markers:
            return cand
    return None


def excerpt(text: str, head: int = 170, tail: int = 80) -> str:
    """Collapse whitespace and elide the middle of long text to head … tail."""
    text = " ".join(text.split())
    if len(text) <= head + tail + 5:
        return text
    return f"{text[:head]} … {text[-tail:]}"


def build_beats(words: list[dict], file_id: str) -> list[dict]:
    """Group words into pause/sentence-bounded beats, then attach gaps and review flags."""
    beats: list[dict] = []
    cur: list[dict] = []

    def flush():
        """Emit the accumulated words as one beat record (with conf/sentence stats)."""
        if not cur:
            return
        ws = cur
        text = " ".join(w["text"] for w in ws).strip()
        confs = [w["conf"] for w in ws if w.get("conf") is not None]
        beats.append({
            "id": f"{file_id}/b{len(beats):04d}", "file_id": file_id,
            "word_ids": [w["id"] for w in ws],
            "start": round(ws[0]["start"], 3), "end": round(ws[-1]["end"], 3),
            "duration": round(ws[-1]["end"] - ws[0]["start"], 3),
            "n_words": len(ws), "text": text,
            "mean_conf": round(sum(confs) / len(confs), 3) if confs else None,
            "min_conf": round(min(confs), 3) if confs else None,
            "ends_sentence": ends_sentence(text),
            "chunk_ids": sorted({w.get("chunk_id") for w in ws if w.get("chunk_id")}),
        })

    for i, w in enumerate(words):
        if not cur:
            cur = [w]
            continue
        gap = w["start"] - cur[-1]["end"]
        cur_dur = cur[-1]["end"] - cur[0]["start"]
        # Pause-driven: a real gap ends a beat. Punctuation only splits a long pause-free
        # run (so beats do NOT collapse onto faster-whisper's per-phrase segmentation).
        if gap >= BEAT_PAUSE or (ends_sentence(cur[-1]["text"]) and cur_dur >= LONG_BEAT_SPLIT):
            flush()
            cur = [w]
        else:
            cur.append(w)
    flush()

    # attach prev/next gaps + flags
    for i, b in enumerate(beats):
        b["prev_gap"] = round(b["start"] - beats[i - 1]["end"], 3) if i > 0 else None
        b["next_gap"] = round(beats[i + 1]["start"] - b["end"], 3) if i < len(beats) - 1 else None
        flags = []
        if b["duration"] < NONSPEECH_MAXDUR and b["n_words"] <= 3 \
                and (b["mean_conf"] is None or b["mean_conf"] < LOWCONF_MEAN) \
                and (b["prev_gap"] or 0) >= BEAT_PAUSE and (b["next_gap"] or 0) >= BEAT_PAUSE:
            flags.append("nonspeech_suspect")
        if b["mean_conf"] is not None and b["mean_conf"] < LOWCONF_MEAN:
            flags.append("low_conf")
        if b["n_words"] <= 2:
            flags.append("short")
        b["flags"] = flags
    return beats


def build_segments(beats: list[dict], file_id: str, markers: set[str]) -> list[dict]:
    """Group beats into idea-unit segments via pauses, completed sentences, and discourse markers
    (from `markers`, the language profile's lexicon)."""
    segments: list[dict] = []
    cur: list[dict] = []
    start_reason = ["start of window"]

    def flush(end_reason: list[str]):
        """Emit the accumulated beats as one segment record, recording boundary reasons and warnings."""
        if not cur:
            return
        bs = cur
        text = " ".join(b["text"] for b in bs).strip()
        confs = [b["mean_conf"] for b in bs if b["mean_conf"] is not None]
        sig = sorted({s for r in (start_reason + end_reason) for s in [r.split(" ")[0]]})
        seg = {
            "id": f"{file_id}/seg{len(segments):04d}", "file_id": file_id,
            "start": bs[0]["start"], "end": bs[-1]["end"],
            "duration": round(bs[-1]["end"] - bs[0]["start"], 3),
            "beat_ids": [b["id"] for b in bs], "n_beats": len(bs),
            "n_words": sum(b["n_words"] for b in bs), "text": excerpt(text),
            "mean_conf": round(sum(confs) / len(confs), 3) if confs else None,
            "min_conf": round(min(b["min_conf"] for b in bs if b["min_conf"] is not None), 3)
            if any(b["min_conf"] is not None for b in bs) else None,
            "boundary_reasons": list(start_reason),
            "end_reason": list(end_reason),
            "signals_used": sig,
            "warnings": [],
        }
        w = seg["warnings"]
        if seg["duration"] < TINY_SEG:
            w.append("tiny (<1.5s) — likely a fragment/false-start; keep for the relation layer")
        if seg["duration"] > HUGE_SEG:
            w.append("very long (>90s) — may be one long take, or may need internal boundaries")
        if seg["mean_conf"] is not None and seg["mean_conf"] < LOWCONF_MEAN:
            w.append("low mean confidence")
        if any("nonspeech_suspect" in b["flags"] for b in bs):
            w.append("contains a non-speech-suspect beat")
        # mid-thought: segment ended on a pure pause while the last beat did not complete a sentence
        if end_reason and end_reason[0].startswith(("long pause", "medium pause")) \
                and not bs[-1]["ends_sentence"]:
            w.append("possible mid-thought boundary (paused before sentence completed)")
        segments.append(seg)

    for i, b in enumerate(beats):
        if not cur:
            cur = [b]
            continue
        prev = cur[-1]
        gap = max(0.0, b["start"] - prev["end"])
        prev_complete = prev["ends_sentence"]
        marker = leading_marker([{"text": t} for t in b["text"].split()], markers)

        boundary, reason = False, None
        if gap >= SEG_LONG_PAUSE:
            boundary, reason = True, f"long pause {gap:.2f}s (silence)"
        elif gap >= SEG_MED_PAUSE and prev_complete:
            boundary, reason = True, f"medium pause {gap:.2f}s after completed sentence"
        elif prev_complete and marker and gap >= MARKER_MIN_GAP:
            boundary, reason = True, f"discourse-marker '{marker}' after completed sentence (gap {gap:.2f}s)"

        if boundary:
            flush(end_reason=[reason])
            start_reason = [reason]
            cur = [b]
        else:
            cur.append(b)
    flush(end_reason=["end of window"])
    return segments


def attach_rms(segments: list[dict], values: list[float], frame_s: float,
               window_start: float) -> list[dict]:
    """ADDITIVE: fold the prep loudness envelope into each segment as mean_rms / peak_rms (0..1
    relative loudness). Pure: `values[i]` is the loudness of the frame starting at
    window_start + i*frame_s (see prep.vad.rms_envelope). The text transcript erases HOW a take was
    delivered; loudness restores it, so the decide pass can prefer the louder, clearer take of a
    retake. A quiet segment gets a warning that surfaces as a [quiet] tag in the prompt view.
    No-op if the envelope is empty or frame_s is non-positive. Mutates + returns `segments`."""
    if not values or frame_s <= 0:
        return segments
    n = len(values)
    for s in segments:
        i = max(0, min(int((s["start"] - window_start) / frame_s), n))
        j = max(i + 1, min(int((s["end"] - window_start) / frame_s), n))
        win = values[i:j]
        if not win:
            continue
        s["mean_rms"] = round(sum(win) / len(win), 3)
        s["peak_rms"] = round(max(win), 3)
        if s["mean_rms"] < QUIET_MEAN_RMS:
            s.setdefault("warnings", []).append(
                "quiet delivery (low loudness) — may be mumbled/low-energy; prefer a louder "
                "take of the same content")
    return segments
