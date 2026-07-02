#!/usr/bin/env python3
"""nonspeech.py — the deterministic non-speech trim the LLM cannot do.

`audible_nonspeech_regions` finds the editor's blind spot: audible no-word gaps (coughs, mumbles,
throat-clears) the ASR never transcribed and the VAD won't trim. `inject_nonspeech_spans` folds both the
VAD silence (dead air) and those audible gaps into the plan as deterministic span decisions — silence
auto-removes, short audible blips auto-cut (review-gated), longer ones are flagged (may be intentional
silent work). The LLM references word ids only and can't touch any of this, so code must."""
from __future__ import annotations

from lazydit.core import schemas as S


def audible_nonspeech_regions(words, vad_silence, min_gap=0.5, max_sil=0.5):
    """Find regions BETWEEN consecutive transcribed words that are AUDIBLE (mostly NOT VAD silence) yet
    contain NO words — the editor's blind spot: coughs, mumbles, throat-clears, under-breath asides the
    ASR never transcribed and the VAD won't auto-trim (not silent enough). The LLM cannot reference them
    (no word ids), so deterministic code surfaces them. Returns [(start, end, dur)] sorted by start."""
    ws = sorted(words, key=lambda w: w["start"])
    sil = sorted([float(s["start"]), float(s["end"])] for s in (vad_silence or []))

    def sil_frac(a, b):
        if b <= a:
            return 1.0
        ov = sum(max(0.0, min(b, e) - max(a, s)) for s, e in sil)
        return ov / (b - a)

    out = []
    for a, b in zip(ws, ws[1:]):
        gap = b["start"] - a["end"]
        if gap >= min_gap and sil_frac(a["end"], b["start"]) < max_sil:
            out.append((round(a["end"], 3), round(b["start"], 3), round(gap, 3)))
    return out


def inject_nonspeech_spans(plan, ctx, words, vad_silence, file_id, ns_min_gap=0.5, ns_cut_max=2.0):
    """HYBRID non-speech trim (deterministic — the LLM never sees these). Mutates `plan` in place and
    registers synthetic spans in ctx['span_by_id'] so later id->time resolution works:
      * one auto-remove span per VAD silence interval (dead air; AUTO, no review);
      * for each AUDIBLE no-word region, auto-cut SHORT blips (review-gated, likely cough/mumble) and
        FLAG longer ones as a review_region (kept; may be intentional silent work, e.g. typing).
    Returns (n_cut, n_flag) for the audible-non-speech pass."""
    if vad_silence:
        for k, iv in enumerate(vad_silence):
            sid = f"{file_id}/vadsil{k:04d}"
            ctx["span_by_id"][sid] = {"id": sid, "type": "vad_silence",
                                      "start": iv["start"], "end": iv["end"]}
            plan.span_decisions.append(S.SpanDecision(
                proposed_action="remove", span_id=sid, review_required=False, confidence=1.0,
                reason="VAD non-speech (dead air) — deterministic auto-trim"))

    ns_cut = ns_flag = 0
    # Require VAD silence to run the audible-non-speech pass: with no vad.json, sil_frac is 0 over every
    # gap, so EVERY no-word pause would falsely register as "audible non-speech" and flood the plan with
    # cuts/flags. No VAD evidence -> stay review-first and inject nothing here.
    if ns_min_gap > 0 and vad_silence:
        for k, (a, b, dur) in enumerate(audible_nonspeech_regions(words, vad_silence, ns_min_gap)):
            sid = f"{file_id}/nonspeech{k:04d}"
            ctx["span_by_id"][sid] = {"id": sid, "type": "audible_nonspeech", "start": a, "end": b}
            if 0 < ns_cut_max and dur <= ns_cut_max:        # short -> surgical auto-trim (review-gated)
                plan.span_decisions.append(S.SpanDecision(
                    proposed_action="remove", span_id=sid, review_required=True,
                    review_reason=f"audible non-speech, no transcript ({dur:.1f}s) — likely cough/mumble/aside",
                    confidence=0.6, reason=f"audible non-speech, no transcribed words ({dur:.1f}s)"))
                ns_cut += 1
            else:                                           # long -> keep but FLAG (may be silent work)
                plan.review_regions.append(S.ReviewRegion(
                    reason=f"audible non-speech, no transcribed words ({dur:.1f}s) — kept (may be "
                           f"intentional silent work, e.g. typing); review", linked_ids=[sid], start=a, end=b))
                ns_flag += 1
    return ns_cut, ns_flag
