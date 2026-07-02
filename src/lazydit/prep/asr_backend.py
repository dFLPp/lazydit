#!/usr/bin/env python3
"""asr_backend.py — the faster-whisper ASR backend.

Owns the device/model fallback ladder, the transcribe call, and shaping the engine's segments into
source-time word/chunk records. No CLI/file I/O lives here — that is the `asr` stage entry point's job.
"""
from __future__ import annotations

import time


def cuda_count() -> int:
    """Number of CUDA devices visible to CTranslate2, or 0 if unavailable."""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def build_candidates(model: str, device: str, n_cuda: int | None = None) -> list[tuple[str, str, str]]:
    """(device, model_size, compute_type) ladder, de-duplicated. Pass `n_cuda` (from ONE cuda_count()
    probe) so the ladder and its caller agree on what was visible; None probes here for back-compat.
    An EXPLICIT --device cuda gets a GPU-only ladder — degrading an explicit CUDA request to CPU must
    fail loudly (the caller raises), never silently produce a slow, materially worse artifact."""
    if n_cuda is None:
        n_cuda = cuda_count()
    cands: list[tuple[str, str, str]] = []
    if device in ("auto", "cuda") and n_cuda > 0:
        cands.append(("cuda", model, "int8_float16"))
        # large-v3-turbo is ~half the VRAM of large-v3 with near-equal transcription quality, so it
        # fits a small (e.g. 4 GB) GPU where large-v3 OOMs — a far better fallback than medium.
        if model not in ("large-v3-turbo", "medium"):
            cands.append(("cuda", "large-v3-turbo", "int8_float16"))
        if model != "medium":
            cands.append(("cuda", "medium", "int8_float16"))
    if device == "cuda":
        return cands                        # explicit CUDA: no CPU floor — exhaust on-GPU and raise
    # CPU is the robust floor (no cuDNN needed) for 'auto'/'cpu'
    cands.append(("cpu", model, "int8"))
    cands.append(("cpu", "medium", "int8"))
    cands.append(("cpu", "small", "int8"))
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def transcribe(audio: str, language: str, model: str, device: str, vad_pref: str = "auto"):
    """Try the fallback ladder; return (segments, info, used, attempts, vad_used, runtime_s).
    vad_pref controls the in-transcriber VAD prefilter: 'auto'/'on' keep faster-whisper's VAD (skips
    silence -> avoids hallucinations but DROPS quiet/disfluent speech the editor needs); 'off' transcribes
    everything (captures stutters/fillers, at the cost of some hallucinated words in true silence)."""
    # "off" is STRICT — only vad_filter=False. It must NEVER silently fall back to the silence-skipping
    # prefilter (vad=True) on a transient transcribe error: that would drop the disfluent retakes this
    # editor exists to catch and still report success. ("on"/"auto" may degrade to off — that captures
    # MORE speech, which is harmless for editing.)
    vad_order = {"auto": (True, False), "on": (True, False), "off": (False,)}.get(vad_pref, (True, False))
    attempts: list[dict] = []
    last_err = None
    # ONE cuda probe shared with build_candidates. A CUDA request that finds no device must be
    # visible: explicit --device cuda refuses to run at all (silent CPU produces a 7x-slower,
    # materially worse artifact); --device auto records a pseudo-attempt so the report's Fallbacks
    # section names the cause (usually the LD_LIBRARY_PATH trap) instead of showing fellback=False.
    n_cuda = cuda_count()
    if device in ("auto", "cuda") and n_cuda == 0:
        attempts.append({"device": "cuda", "model": model, "compute": "int8_float16", "stage": "probe",
                         "error": "no CUDA device visible to ctranslate2 "
                                  "(check LD_LIBRARY_PATH / the [gpu] extra's nvidia libs)"})
        if device == "cuda":
            raise RuntimeError("--device cuda requested but no CUDA device is visible to ctranslate2 "
                               "(check LD_LIBRARY_PATH / `pip install -e .[gpu]`); refusing to fall "
                               "back to CPU silently — use --device auto to allow CPU")

    from faster_whisper import WhisperModel  # imported here so missing-dep errors are explicit

    for dev, msize, ct in build_candidates(model, device, n_cuda):
        try:
            m = WhisperModel(msize, device=dev, compute_type=ct)
        except Exception as e:  # OOM on load, missing cuDNN, download failure, ...
            attempts.append({"device": dev, "model": msize, "compute": ct,
                             "stage": "load", "error": str(e)[:300]})
            last_err = e
            continue
        for vad in vad_order:
            try:
                t0 = time.monotonic()
                segs, info = m.transcribe(audio, language=language, word_timestamps=True,
                                          vad_filter=vad, beam_size=5)
                seglist = list(segs)  # consuming the generator runs the transcription
                return seglist, info, (dev, msize, ct), attempts, vad, time.monotonic() - t0
            except Exception as e:
                attempts.append({"device": dev, "model": msize, "compute": ct,
                                 "stage": f"transcribe(vad={vad})", "error": str(e)[:300]})
                last_err = e
                continue
    raise RuntimeError(f"all ASR attempts failed; last error: {last_err}")


def build_records(segs, file_id: str, offset: float, window_end: float | None = None):
    """Shape faster-whisper segments into source-time word + chunk records (ids assigned in order).
    Timestamps are shifted by `offset` (the window start) back into ORIGINAL source time. Word spans are
    validated: a word with no start/end is dropped (it can't be placed), an inverted [start,end] is
    swapped, and times are clamped into [offset, window_end] when the window end is known — so a stray
    span can't skew the min/max interval math or mis-bucket a word by midpoint downstream. Returns
    (words, chunks)."""
    words, chunks = [], []
    wi = 0
    for ci, seg in enumerate(segs):
        chunk_id = f"{file_id}/asr{ci:04d}"
        chunks.append({
            "id": chunk_id,
            "start": round(seg.start + offset, 3), "end": round(seg.end + offset, 3),
            "text": seg.text.strip(),
            "avg_logprob": round(getattr(seg, "avg_logprob", 0.0), 4),
            "no_speech_prob": round(getattr(seg, "no_speech_prob", 0.0), 4),
        })
        for w in (seg.words or []):
            ws, we = getattr(w, "start", None), getattr(w, "end", None)
            if ws is None or we is None:          # faster-whisper occasionally omits a word's timing
                continue                          # -> drop: an untimed word can't be placed on the cut
            a = round(ws + offset, 3)
            b = round(we + offset, 3)
            if b < a:                             # repair an inverted span instead of skewing the interval
                a, b = b, a
            if window_end is not None:            # clamp into the transcription window [offset, window_end]
                a = min(max(a, offset), window_end)
                b = min(max(b, offset), window_end)
            conf = getattr(w, "probability", None)
            words.append({
                "id": f"{file_id}/w{wi:04d}", "chunk_id": chunk_id,
                "text": w.word.strip(),
                "start": a, "end": b,
                "conf": round(conf, 4) if conf is not None else None,
            })
            wi += 1
    return words, chunks
