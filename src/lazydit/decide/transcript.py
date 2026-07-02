#!/usr/bin/env python3
"""transcript.py — build the LLM-facing prompt views for the editorial pass.

`build_plan_global_outline` is the compact id/time/text outline fed to chapter DISCOVERY; the chapter
retake prompt (`build_plan_transcript`) renders each take's full word-timestamped transcript so the model
can compare takes and cut by word_id RANGE. Pure string building — references IDs only, never invents
time. Deterministic code (elsewhere) owns all timestamps."""
from __future__ import annotations


def mmss(t):
    """Format seconds as m:ss for human-readable report/prompt lines (clamped at 0)."""
    t = max(0.0, float(t)); return f"{int(t // 60)}:{int(t % 60):02d}"


def build_plan_global_outline(segs, beat_text, gaps=None, macro_min_s=3.0):
    """Render a compact id/time/dur/conf/loudness + text outline of `segs`. This is the input to the
    chapter-DISCOVERY pass (chapters.py), which labels each segment so re-records of one step group
    together. A long inter-segment pause (>= macro_min_s) is called out on its own line as a candidate
    take/topic boundary: a re-record or a new step almost always starts after a long silence, so this
    macro pre-pass gives the model concrete break anchors instead of only 90-char text snippets.
    `gaps` is the ctx gap list (each with prev_segment + duration); omit it to skip the boundary hints."""
    big = {}
    for g in (gaps or []):
        try:
            dur = float(g.get("duration", 0.0))
        except (TypeError, ValueError):
            continue
        if dur >= macro_min_s:
            big[str(g.get("prev_segment", "")).split("/")[-1]] = dur
    L = ["=== SEGMENT OUTLINE (id [time] dur conf loud: text) — assign each to a chapter ===",
         "A '--- long pause ---' line marks a likely take/topic boundary (a re-record or a new step "
         "usually starts after a long silence). conf=mean word confidence, loud=relative loudness 0..1."]
    for s in segs:
        sid = s["id"].split("/")[-1]
        sig = f" {s['end'] - s['start']:.0f}s"
        conf, loud = s.get("mean_conf"), s.get("mean_rms")
        sig += f" conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
        sig += f" loud={loud:.2f}" if isinstance(loud, (int, float)) else ""
        L.append(f"{sid} [{mmss(s['start'])}-{mmss(s['end'])}]{sig}: {beat_text(s)[:200]}")
        if sid in big:
            L.append(f"   --- long pause {big[sid]:.1f}s (likely take/topic boundary) ---")
    return "\n".join(L)


def _words_in(words, start, end):
    """Return the transcript words whose midpoint falls within [start, end], in time order."""
    sel = [w for w in words if start <= 0.5 * (w["start"] + w["end"]) < end]
    return sorted(sel, key=lambda w: w["start"])


def build_plan_transcript(focus_segs, context_segs, all_segs, chapter_label, beat_text, words,
                          vad_silence=None):
    """Build one chapter's RETAKE prompt in TRANSCRIPT VIEW: render the chapter's segments (focus +
    optional sub-batch context) as full word-timestamped `<word_id>: <text>` lines in timeline order,
    each tagged DECIDE (return a decision) or CONTEXT (compare against; you MAY remove a worse take).
    Segments can be far apart (a re-record): globally-adjacent pairs note the VAD gap, non-adjacent
    pairs are flagged so the model sees the two takes are separated by other content. IDs only."""
    short = lambda x: x.split("/")[-1]
    vad_silence = vad_silence or []
    idx = {s["id"]: i for i, s in enumerate(all_segs)}
    focus_ids = {s["id"] for s in focus_segs}
    combined = sorted(list(focus_segs) + list(context_segs), key=lambda s: s["start"])
    L = [f"CHAPTER: {chapter_label}", "",
         "Below are the takes/material of ONE chapter, in timeline order, each as its full "
         "word-timestamped transcript. Find RETAKES: keep the BEST take, remove the worse one(s). "
         "Segments tagged DECIDE need a segment_decision; segments tagged CONTEXT are for comparison "
         "but you MAY remove one if it is a worse take. Cite the surviving take in referenced_ids.",
         "Segment headers carry DELIVERY signals: conf = mean word confidence 0..1 (low = mumbled/"
         "unclear delivery, or words the transcriber may have hallucinated in silence), rms = relative "
         "loudness 0..1 (low = quiet/under-breath delivery), and quality tags in [brackets]. Between "
         "equal-content takes prefer the higher-conf, louder one; treat very low-conf runs skeptically "
         "— they often carry no usable audio.", "",
         "=== CHAPTER SEGMENTS (full transcript, word ids) ==="]
    for k, s in enumerate(combined):
        tag = "DECIDE" if s["id"] in focus_ids else "CONTEXT"
        conf, loud = s.get("mean_conf"), s.get("mean_rms")
        sig = f" conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
        sig += f" rms={loud:.2f}" if isinstance(loud, (int, float)) else ""
        tags = []
        for w in s.get("warnings") or []:
            if "low mean confidence" in w:
                tags.append("low-conf")
            elif "non-speech-suspect" in w:
                tags.append("nonspeech-suspect")
            elif "mid-thought" in w:
                tags.append("mid-thought-boundary")
            elif "quiet delivery" in w:
                tags.append("quiet")
        sig += f" [{', '.join(tags)}]" if tags else ""
        L.append(f"\n[{tag}] {short(s['id'])} [{mmss(s['start'])}-{mmss(s['end'])}] "
                 f"dur={s['end'] - s['start']:.0f}s{sig}")
        sw = _words_in(words, s["start"], s["end"])
        if sw:
            L.append("   transcript (word_id: text):")
            for w in sw:
                L.append(f"     {short(w['id'])}: {w['text']}")
        else:
            L.append("   transcript: (no words in window)")
        if k + 1 < len(combined):                       # relationship to the next segment in this view
            nxt = combined[k + 1]
            gi, ni = idx.get(s["id"], -1), idx.get(nxt["id"], -1)
            if gi >= 0 and ni == gi + 1:                # globally adjacent -> note the trimmable VAD gap
                sil = sum(max(0.0, min(iv["end"], nxt["start"]) - max(iv["start"], s["end"]))
                          for iv in vad_silence) if vad_silence else 0.0
                gap = nxt["start"] - s["end"]
                if gap > 1e-6:
                    note = f" (VAD non-speech {sil:.1f}s of {gap:.1f}s)" if vad_silence else ""
                    L.append(f"   -- gap to {short(nxt['id'])}: {gap:.1f}s{note} --")
            else:                                       # far apart -> two takes separated by other content
                between = abs(ni - gi) - 1 if (gi >= 0 and ni >= 0) else 0
                L.append(f"   -- NON-ADJACENT to {short(nxt['id'])}: {mmss(s['end'])}->{mmss(nxt['start'])} "
                         f"(~{between} segment(s) of other content between; a later take may be here) --")
    decide_ids = [short(s["id"]) for s in sorted(focus_segs, key=lambda s: s["start"])]
    L += ["", f"Return one segment_decision for EACH DECIDE id: {decide_ids}.",
          "Remove a superseded whole take as a segment_decision; remove a partial redo / false start / "
          "filler as a span_decision with a word_ids range (first..last). Cite the surviving take in "
          "referenced_ids. Reference IDs only; do not invent timestamps."]
    return "\n".join(L)
