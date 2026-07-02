#!/usr/bin/env python3
"""
chapters.py — group segments into CHAPTERS for the retake/supersession pass.

A chapter is one topic or step of the tutorial (a take + its re-records). Retakes are often NON-LOCAL
— the speaker re-records all/part of "problem 1" AFTER "problem 2", or in a video that ingest already
concatenated into the one continuous timeline — so a chapter is an arbitrary, possibly NON-CONTIGUOUS
SET of segments. The decide pass then compares takes WITHIN a chapter and keeps the best.

Chapters are a TOTAL partition (every segment belongs to exactly one). Two sources, merged:
  - manual: a user-declared chapters file (time ranges and/or segment ids) — authoritative, zero tokens.
  - discovered: one LLM pass that labels each remaining segment semantically (re-records share a label).
Grouping is the model's SEMANTIC judgment or the user's declaration — never lexical/word similarity.

This module owns NO time math beyond range->segment containment; the decide/plan stages resolve ids.
"""
from __future__ import annotations

import json
import os

from lazydit.decide.adapters.base import SchemaError, _id_like
from lazydit.decide.prompts import CHAPTER_ASSIGN_PROMPT, CHAPTER_ASSIGN_SCHEMA


class ChaptersPending(Exception):
    """LLM chapter discovery is PENDING (manual provider wrote the prompt; no reply pasted yet).
    Distinct from a discovery FAILURE (which degrades to 'misc'): a pending discovery must stop the
    plan pass — building batches from a misc partition would waste calls and orphan pasted replies
    once the real chaptering (and therefore every batch cache id) changes."""


def _short(x) -> str:
    """Last path component of an id (the SHORT form the prompts print)."""
    return str(x).split("/")[-1]


def _to_seconds(t) -> float:
    """Parse a declared time as seconds: a number, or a clock string 'm:ss' / 'h:mm:ss'."""
    if isinstance(t, (int, float)):
        return float(t)
    s = str(t).strip()
    if ":" in s:
        sec = 0.0
        for p in s.split(":"):
            sec = sec * 60 + float(p)
        return sec
    return float(s)


def validate_chapter_assign(obj, expected_short_ids):
    """Validate the chapter-assignment fragment: an 'assignments' array of {segment_id, chapter} with
    one entry per requested segment id (IDs only, non-empty labels). Raises SchemaError; returns obj."""
    if not isinstance(obj, dict):
        raise SchemaError("response must be a JSON object")
    asg = obj.get("assignments")
    if not isinstance(asg, list):
        raise SchemaError("response must contain an 'assignments' array")
    seen = set()
    for a in asg:
        if not isinstance(a, dict) or "segment_id" not in a or "chapter" not in a:
            raise SchemaError(f"assignment needs segment_id + chapter: {str(a)[:120]}")
        if not _id_like(a.get("segment_id")):
            raise SchemaError(f"segment_id must be an ID: '{a.get('segment_id')}'")
        if not str(a.get("chapter", "")).strip():
            raise SchemaError(f"chapter label must be non-empty: {str(a)[:120]}")
        seen.add(_short(a["segment_id"]))
    missing = [i for i in expected_short_ids if i not in seen]
    if missing:
        raise SchemaError(f"no chapter assignment returned for: {missing}")
    return obj


def load_manual_chapters(path):
    """Load a user-declared chapters file ({"chapters": [...]}), or None if no path / file is given.
    Each chapter has a label and either time `ranges` ([["m:ss","m:ss"], ...]) and/or explicit
    `segment_ids` — multiple ranges express a non-contiguous (re-recorded) chapter."""
    if not path or not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8"))


def assign_from_manual(doc, segs) -> dict:
    """Map full segment_id -> chapter label from a manual doc. A segment matches by explicit id or by
    its MIDPOINT falling in one of the chapter's ranges. An explicit id is authoritative (it beats a
    range match), but the FIRST declaring chapter wins on any overlap — a segment declared explicitly
    in two chapters keeps the first and warns, matching the deterministic first-wins contract."""
    out: dict = {}
    explicit: set = set()                                 # ids pinned by an explicit segment_ids decl
    if not doc:
        return out
    for ch in doc.get("chapters", []) or []:
        label = str(ch.get("label") or ch.get("id") or "").strip()
        if not label:
            continue
        ranges = []
        for a, b in (ch.get("ranges", []) or []):
            lo, hi = _to_seconds(a), _to_seconds(b)
            if hi < lo:                                   # inverted decl ([end, start]): a silent
                print(f"  chapters: WARNING inverted range {[a, b]} in '{label}' — swapped")
                lo, hi = hi, lo
            ranges.append((lo, hi))
        ids = {str(x) for x in (ch.get("segment_ids", []) or [])}
        for s in segs:
            mid = 0.5 * (s["start"] + s["end"])
            if s["id"] in ids or _short(s["id"]) in ids:
                if s["id"] in explicit and out.get(s["id"]) != label:  # already pinned elsewhere
                    print(f"  chapters: WARNING segment {_short(s['id'])} declared in both "
                          f"'{out[s['id']]}' and '{label}' — keeping '{out[s['id']]}' (first wins)")
                    continue
                out[s["id"]] = label                          # explicit id: authoritative (beats a range)
                explicit.add(s["id"])
            elif any(a <= mid < b for a, b in ranges):
                out.setdefault(s["id"], label)                # range: first declaring chapter wins
    return out


def assign_from_llm(remaining, outline_text, adapter, resume=True) -> dict:
    """One LLM pass labelling each REMAINING segment with a chapter (re-records share a label). Returns
    full segment_id -> label; degrades to {} (everything falls to 'misc') on a provider/validation
    FAILURE so the decide pass can still proceed, but raises ChaptersPending when a manual provider
    has written the prompt and is waiting for a pasted reply — pending is not failure."""
    if not remaining or adapter is None:
        return {}
    expected = [_short(s["id"]) for s in remaining]
    prev_validate = adapter.validate
    adapter.validate = validate_chapter_assign            # swap in the chapter contract for this call
    try:
        out = (adapter.try_resume("chapters", expected) if resume else None) or \
            adapter.complete_json("chapters", CHAPTER_ASSIGN_PROMPT, outline_text,
                                  CHAPTER_ASSIGN_SCHEMA, expected)
    except Exception as e:
        print(f"  chapters: discovery failed ({e}); falling back to one 'misc' chapter")
        return {}
    finally:
        adapter.validate = prev_validate
    if out is None:
        raise ChaptersPending("chapters discovery pending — paste the provider reply and re-run")
    if not out:
        return {}
    short_to_seg = {_short(s["id"]): s for s in remaining}
    result: dict = {}
    for a in out.get("assignments", []) or []:
        s = short_to_seg.get(_short(a["segment_id"]))
        if s:
            result[s["id"]] = str(a["chapter"]).strip() or "misc"
    return result


def resolve_chapters(segs, manual_doc, adapter, mode, outline_fn, resume,
                     file_id, provider, out_dir) -> list:
    """Resolve the chapter partition and write chapters.json. Manual declarations win; LLM discovery
    fills the remainder (mode 'both'); 'manual'/'auto' restrict to one source. Anything still
    unassigned falls to a 'misc' chapter so EVERY segment is decided. Chapters are ordered by first
    timeline appearance (= narrative order) and may be non-contiguous. Returns the chapter list:
    [{id, label, order_index, provenance, segment_ids}]."""
    manual_map = assign_from_manual(manual_doc, segs) if (manual_doc and mode in ("manual", "both")) else {}
    assigned = dict(manual_map)
    remaining = [s for s in segs if s["id"] not in assigned]
    llm_map = {}
    if remaining and mode in ("auto", "both"):
        llm_map = assign_from_llm(remaining, outline_fn(remaining), adapter, resume)
    assigned.update(llm_map)
    for s in segs:
        assigned.setdefault(s["id"], "misc")                  # totality: no segment left unchaptered

    manual_ids, discovered_ids = set(manual_map), set(llm_map)

    def prov(ss):
        n_man = sum(1 for s in ss if s["id"] in manual_ids)
        n_dis = sum(1 for s in ss if s["id"] in discovered_ids)
        if n_man == len(ss):
            return "manual"
        if n_dis == len(ss):
            return "discovered"
        return "misc" if (n_man == 0 and n_dis == 0) else "mixed"

    by_label: dict = {}
    for s in sorted(segs, key=lambda x: x["start"]):          # timeline order -> first appearance ranks
        by_label.setdefault(assigned[s["id"]], []).append(s)
    chapters = []
    for i, (label, ss) in enumerate(sorted(by_label.items(), key=lambda kv: kv[1][0]["start"])):
        chapters.append({"id": f"ch{i:02d}", "label": label, "order_index": i,
                         "provenance": prov(ss), "segment_ids": [s["id"] for s in ss]})

    json.dump({"file_id": file_id, "provider": provider, "mode": mode, "chapters": chapters},
              open(os.path.join(out_dir, "chapters.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    return chapters


def chapter_batches(chapter_segs, max_segs, x, y) -> list:
    """Split one chapter's segments into LLM batches. A chapter that fits is one batch (all segments in
    the comparison view). A larger chapter is sub-batched into focus blocks of `max_segs`, each given
    x previous + y next segments FROM THE SAME CHAPTER as read-only-ish CONTEXT (overlap the decide
    pass resolves remove-dominant). Returns [{focus, context, bj}]."""
    segs = sorted(chapter_segs, key=lambda s: s["start"])
    n = len(segs)
    if n <= max_segs:
        return [{"focus": segs, "context": [], "bj": 0}]
    out, bj, i, F = [], 0, 0, max(1, max_segs)
    while i < n:
        focus = segs[i:i + F]
        context = segs[max(0, i - x):i] + segs[i + F:i + F + y]
        out.append({"focus": focus, "context": context, "bj": bj})
        bj, i = bj + 1, i + F
    return out
