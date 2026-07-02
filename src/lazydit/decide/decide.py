#!/usr/bin/env python3
"""
decide.py — the automatic editorial PLAN pass (provider-agnostic), chapter-based retake detection.

Pipeline:  group segments into CHAPTERS (one topic/step = a take + its re-records; manual declaration
+ LLM discovery, see chapters.py)  ->  per chapter, show the LLM every take's FULL word-timestamped
transcript together (segments may be far apart — a re-record) and ask it to KEEP THE BEST TAKE and
REMOVE THE WORSE, citing the counterpart  ->  an ADAPTER emits an EditorialPlan fragment per batch:
keep/remove per segment + the SPEECH cuts as span_decisions referencing word_id RANGES (partial redos,
false starts, fillers), referencing IDs only — never timestamps  ->  deterministic code resolves
overlapping sub-batch votes (remove-dominant), injects an auto-remove span per VAD silence interval
(dead air), runs policy.py in GEOMETRIC mode (cut inside VAD silence -> auto-apply; cut touching speech
-> human review), and derives two keep-interval timelines  ->  every review-required removal is
surfaced as a review_region (a Resolve marker) citing the better take; a kept-later-take that breaks
narrative order is flagged for manual reorder  ->  editorial_plan.json + decision_report.md.

This module is the ORCHESTRATOR + entry point. The pieces live in focused siblings: prompt views in
`transcript`, overlapping-vote resolution in `resolve`, the deterministic non-speech trim in
`nonspeech`, review-region synthesis + ordering in `review`, and the human report in `report`.
Provider via --llm-provider {manual_json | claude_code_cli | codex_cli | anthropic_api}; this file has
NO provider-specific logic (that lives in lazydit.decide.adapters). All providers share ONE plan validator
(lazydit.decide.adapters.base.validate_plan_batch) and the same policy filter; batches resume from cached
raw responses unless --no-resume.

Hard rules: the LLM references word/segment IDs (deterministic code owns time); keep on uncertainty;
only VAD-confirmed non-speech auto-applies — every speech cut is a review flag.

Run (normally via `lazydit decide`; standalone):
  python -m lazydit.decide.decide --dry-run                       # build + write the prompts, no provider call
  python -m lazydit.decide.decide --llm-provider claude_code_cli  # headless Claude Code (no API key if logged in)
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import sys

from lazydit.core import schemas as S
from lazydit.core import workspace
from lazydit.decide import policy as P
from lazydit.decide.batch import run_batches
from lazydit.decide.nonspeech import audible_nonspeech_regions, inject_nonspeech_spans  # noqa: F401 (stable re-export surface)
from lazydit.decide.prompts import PLAN_BATCH_SCHEMA, PLAN_POLICY_PROMPT
from lazydit.decide.report import write_plan_report
from lazydit.decide.resolve import _resolve_seg, _resolve_span
from lazydit.decide.review import _synthesize_review_regions, check_chapter_order  # noqa: F401 (re-export)
from lazydit.decide.transcript import build_plan_global_outline, build_plan_transcript  # noqa: F401 (re-export)

HERE = os.path.dirname(os.path.abspath(__file__))   # default; main() overrides with the --root workspace

EXIT_PENDING = 3   # decide stopped with provider answers still pending (manual flow) — do NOT export


def batch_call_id(spec, x, y, max_segs):
    """Stable cache id for one batch: chapter + sub-batch + context window + max-chapter size + a hash
    of the focus id set + a hash of the focus CONTENT (text excerpt + times). Encoding max_segs and the
    ids means changing --batch-size (which reshapes batches) or the focus segments yields a DIFFERENT
    id; encoding the content means re-prepping the same workspace (same positional seg ids, different
    words/window) also misses the stale cache instead of silently replaying old decisions onto new
    content — segment ids are positional, so the id SET alone cannot detect that."""
    focus = sorted(spec["focus"], key=lambda s: s["id"])
    focus_key = ",".join(s["id"].split("/")[-1] for s in focus)
    h = hashlib.sha1(focus_key.encode("utf-8")).hexdigest()[:8]
    content_key = "\x1e".join(f"{s.get('text', '')}|{s['start']:.3f}-{s['end']:.3f}" for s in focus)
    t = hashlib.sha1(content_key.encode("utf-8")).hexdigest()[:8]
    return f"ch{spec['ci']:02d}b{spec['bj']:02d}x{x}y{y}m{max_segs}_{h}t{t}"


def load_env():
    """Load KEY=VALUE pairs from a local .env into os.environ (without overriding existing vars)."""
    envf = os.path.join(HERE, ".env")
    if os.path.exists(envf):
        for line in open(envf, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_vad_silence():
    """Load VAD non-speech intervals from <root>/out/asr/vad.json if present (the shared VAD-prep
    contract), else return []. Offline, present-file fallback — never required."""
    vp = os.path.join(HERE, "out/asr/vad.json")
    if not os.path.exists(vp):
        return []
    vad = json.load(open(vp, encoding="utf-8"))
    return list(vad.get("silence_intervals", []) or [])


def run_plan_pass(args):
    """One chapter-based plan pass: assign chapters, then per chapter the model emits a plan fragment
    (segment/span/review decisions) over the takes; deterministic code resolves overlapping votes,
    applies apply_policy_plan, derives the timelines, surfaces removals as review regions, and flags
    any chapter left out of narrative order."""
    from lazydit.decide import plan as PL
    from lazydit.decide import chapters as CH
    from lazydit.decide.adapters import make_adapter
    from lazydit.decide.adapters.base import validate_plan_batch

    ctx = PL.load_ctx(HERE)
    segs, gaps = ctx["segs"], ctx["gaps"]
    words = ctx.get("words", [])
    vad_silence = load_vad_silence()

    # beats.json is optional (per-segment text for the prompt); a missing file degrades to no beat text.
    beats_path = os.path.join(HERE, "out/segment/beats.json")
    beats = json.load(open(beats_path, encoding="utf-8"))["beats"] if os.path.exists(beats_path) else []
    file_id = ctx["file_id"]
    os.makedirs(args.out, exist_ok=True)
    beat_by_id = {b["id"]: b for b in beats}
    seg_by_short = ctx["seg_by_short"]

    def beat_text(s):
        return " ".join(beat_by_id[b]["text"] for b in s.get("beat_ids", []) if b in beat_by_id)

    trace_dir = os.path.join(args.out, "raw")
    os.makedirs(trace_dir, exist_ok=True)
    json.dump(PLAN_BATCH_SCHEMA, open(os.path.join(trace_dir, "batch_schema.json"), "w",
                                      encoding="utf-8"), indent=2)

    x, y = max(0, getattr(args, "context_prev", 3)), max(0, getattr(args, "context_next", 3))
    max_segs = max(1, args.batch_size)
    resume = not getattr(args, "no_resume", False)

    adapter = make_adapter(args.llm_provider, args.out)
    adapter.trace_dir = trace_dir

    # ---- chapters: manual declaration + LLM discovery -> total partition (chapters.json) ----
    # dry-run must make NO provider call, so it skips LLM discovery (manual decls + a 'misc' remainder).
    chapter_mode = "manual" if args.dry_run else getattr(args, "chapter_mode", "both")
    manual_doc = CH.load_manual_chapters(getattr(args, "chapters", None))
    # dry-run is inspect-only: keep chapters.json inside trace_dir (raw/), not the real decisions dir.
    ch_out_dir = trace_dir if args.dry_run else args.out
    try:
        chapters = CH.resolve_chapters(
            segs, manual_doc, adapter, chapter_mode,
            lambda ss: build_plan_global_outline(ss, beat_text, gaps),
            resume, file_id, adapter.name, ch_out_dir)
    except CH.ChaptersPending:
        # A pending manual provider must STOP here: proceeding would fold every segment into one
        # 'misc' chapter and build every batch prompt (and cache id) from that wrong chaptering —
        # then the pasted chapters answer would re-shape all batches and orphan any pasted replies.
        print("[decide:plan] chapters discovery PENDING (manual provider) — paste the reply for the "
              f"'chapters' prompt in {os.path.relpath(trace_dir, HERE)}/ and re-run")
        return EXIT_PENDING

    # ---- per-chapter batches (one call per chapter; sub-batch a large chapter with x/y overlap) ----
    batch_specs = []
    for ch in chapters:
        ch_segs = [seg_by_short[s.split("/")[-1]] for s in ch["segment_ids"]
                   if s.split("/")[-1] in seg_by_short]
        for b in CH.chapter_batches(ch_segs, max_segs, x, y):
            batch_specs.append({"ci": ch["order_index"], "label": ch["label"],
                                "focus": b["focus"], "context": b["context"], "bj": b["bj"]})

    system_text = PLAN_POLICY_PROMPT

    def build_user(spec):
        return build_plan_transcript(spec["focus"], spec["context"], segs, spec["label"],
                                     beat_text, words, vad_silence)

    def cid(spec):
        """Stable cache id for this run's window shape — see batch_call_id for the full contract."""
        return batch_call_id(spec, x, y, max_segs)

    # Per-batch reference scoping: the ONLY ids a batch may reference are the segments it was shown
    # (focus + context) and the words inside them. A typo'd-but-existing id from ANOTHER chapter would
    # otherwise resolve to a real interval and silently apply a huge (or wrong) cut in the DEFAULT
    # exported timeline — the worst failure class this pipeline has.
    words_sorted = sorted(words, key=lambda w: 0.5 * (w["start"] + w["end"]))
    word_mids = [0.5 * (w["start"] + w["end"]) for w in words_sorted]

    def spec_allowed_ids(spec):
        """SHORT ids of every segment in this batch's view plus every word whose midpoint falls
        inside one of those segments (the exact selection build_plan_transcript renders)."""
        view = list(spec["focus"]) + list(spec["context"])
        allowed = {s["id"].split("/")[-1] for s in view}
        for s in view:
            i = bisect.bisect_left(word_mids, s["start"])
            j = bisect.bisect_left(word_mids, s["end"])
            for w in words_sorted[i:j]:
                allowed.add(w["id"].split("/")[-1])
        return allowed

    if args.dry_run:
        for spec in batch_specs:
            call_id = cid(spec)
            open(os.path.join(trace_dir, f"{call_id}.dryrun.prompt.txt"), "w", encoding="utf-8").write(
                system_text + "\n\n" + build_user(spec))
            print(f"  [dry-run] {call_id}: chapter '{spec['label']}' "
                  f"{[s['id'].split('/')[-1] for s in spec['focus']]}")
        print(f"[decide:plan dry-run] provider={args.llm_provider} (NOT called) "
              f"chapters={len(chapters)} batches={len(batch_specs)} ctx={x}/{y}; "
              f"prompts -> {os.path.relpath(trace_dir, HERE)}/*.dryrun.prompt.txt")
        return 0

    adapter.validate = validate_plan_batch                 # plan contract for the per-chapter passes
    print(f"[decide:plan] provider={adapter.name} segments={len(segs)} chapters={len(chapters)} "
          f"batches={len(batch_specs)} ctx={x}/{y} max_chapter={max_segs}")

    res = run_batches(adapter, batch_specs, system_text, build_user, cid,
                      PLAN_BATCH_SCHEMA, seg_by_short, file_id, resume,
                      allowed_ids_fn=spec_allowed_ids)
    seg_votes, span_votes = res["seg_votes"], res["span_votes"]
    gap_list, model_regions = res["gap_list"], res["model_regions"]
    failed, pending = res["failed"], res["pending"]

    if pending or failed:
        if failed:
            print(f"\n{len(failed)} batch(es) failed: {[c for c, _ in failed]}")
        if pending:
            print(f"\n{len(pending)} batch(es) pending (manual provider). Re-run after pasting replies.")
        # pending-only exits EXIT_PENDING (not 0): no editorial_plan.json was written, so a caller that
        # chains into export would otherwise silently ship a STALE plan from a prior completed run.
        return EXIT_PENDING if (pending and not failed) else 4

    # resolve overlapping sub-batch votes into one decision per segment / span (remove-dominant)
    plan = S.EditorialPlan(file_id=file_id, provider=adapter.name)
    for sid, votes in seg_votes.items():
        plan.segment_decisions.append(_resolve_seg(votes))
    for key, votes in span_votes.items():
        plan.span_decisions.append(_resolve_span(votes))
    plan.gap_decisions = gap_list
    plan.review_regions = model_regions
    seen_segs = set(seg_votes)

    # fill any segment the model skipped with a conservative keep + review_required (kept + flagged)
    for s in segs:
        sid = s["id"].split("/")[-1]
        if sid not in seen_segs:
            plan.segment_decisions.append(S.SegmentDecision(
                segment_id=s["id"], proposed_action="keep", review_required=True,
                review_reason="no decision returned", confidence=0.0,
                reason="no decision returned for this segment"))

    # diagnostic: a decision whose id resolves to NO candidate would be SILENTLY DROPPED from the
    # timeline (the failure class behind the gap/span id bugs). Surface a count + the offenders.
    seg_ids = {s["id"].split("/")[-1] for s in segs}
    gap_ids = {g["id"].split("/")[-1] for g in gaps}
    unresolved = []
    for sd in plan.segment_decisions:
        if sd.segment_id.split("/")[-1] not in seg_ids:
            unresolved.append(("segment", sd.segment_id))
    for spd in plan.span_decisions:
        if spd.proposed_action in S.CUT_ACTIONS and PL._span_interval(spd, ctx) is None:
            unresolved.append(("span", spd.span_id or (spd.word_ids or ["?"])[0]))
    for gd in plan.gap_decisions:
        if gd.gap_id.split("/")[-1] not in gap_ids:
            unresolved.append(("gap", gd.gap_id))
    if unresolved:
        print(f"  WARNING: {len(unresolved)} decision(s) reference unresolvable ids and would be "
              f"silently dropped: {unresolved[:8]}{' …' if len(unresolved) > 8 else ''}")

    # (1) normalized plan, schema-validated, BEFORE policy
    json.dump({**plan.to_dict(), "stage": "normalized_pre_policy"},
              open(os.path.join(args.out, "normalized_plan.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    # (2) HYBRID non-speech trim (deterministic; the LLM never sees these): auto-remove each VAD silence
    # interval (dead air -> AUTO), and surface AUDIBLE no-word regions (coughs/mumbles) — short blips
    # auto-cut (review-gated), longer ones flagged. Policy then runs GEOMETRIC (AUTO = silence only).
    ns_min_gap = float(getattr(args, "nonspeech_min_gap", 0.5))
    ns_cut_max = float(getattr(args, "nonspeech_cut_max", 2.0))
    ns_cut, ns_flag = inject_nonspeech_spans(plan, ctx, words, vad_silence, file_id, ns_min_gap, ns_cut_max)
    if ns_cut or ns_flag:
        print(f"  audible non-speech: {ns_cut} proposed-cut (review-gated) / {ns_flag} flagged (longer)")

    # policy sets safe_to_auto_apply/review_required, then derive BOTH timelines deterministically
    plan, policy_changes = P.apply_policy_plan(plan, ctx, vad_silence_intervals=vad_silence)
    plan.auto_keep_intervals, plan.proposed_keep_intervals = PL.derive_timelines(plan, ctx, vad_silence)

    # a boundary gap dropped with a removed take that carried VAD speech (unworded audio) must leave
    # a marker — the derivation cut it without any decision, and silent speech cuts are forbidden.
    for g in PL.boundary_dropped_speech_gaps(plan, ctx):
        plan.review_regions.append(S.ReviewRegion.from_dict({
            "reason": "cut-boundary gap dropped with the removed take carried VAD speech (no "
                      "transcribed words) — verify no wanted audio was lost",
            "linked_ids": [g["id"]], "start": g["start"], "end": g["end"]}))

    # every review-required removal -> a review_region (Resolve marker); flag chapters left out of order
    _synthesize_review_regions(plan, ctx)
    n_reorder = check_chapter_order(plan, chapters, ctx)
    if n_reorder:
        print(f"  ordering: {n_reorder} chapter(s) need manual reorder (a later take was kept)")

    json.dump({**plan.to_dict(), "stage": "post_policy"},
              open(os.path.join(args.out, "editorial_plan.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    json.dump({"policy_changes": policy_changes},
              open(os.path.join(args.out, "policy_changes.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    json.dump({"auto_keep_intervals": plan.auto_keep_intervals,
               "proposed_keep_intervals": plan.proposed_keep_intervals},
              open(os.path.join(args.out, "derived_keep_intervals.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    write_plan_report(args.out, segs, ctx, beat_text, plan, policy_changes, adapter.name, chapters)
    print(f"plan: {len(plan.segment_decisions)} seg / {len(plan.span_decisions)} span / "
          f"{len(plan.gap_decisions)} gap / {len(plan.review_regions)} review -> "
          f"{os.path.relpath(args.out, HERE)}/editorial_plan.json")
    return 0


def main():
    """CLI entry: parse args, load env, and run the editorial PLAN pass — assign chapters, call the
    chosen provider per chapter, apply policy, and write the editorial plan + report. Returns an exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-provider", default=os.environ.get("LLM_PROVIDER", "manual_json"),
                    choices=["manual_json", "claude_code_cli", "codex_cli", "anthropic_api"])
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("LLM_BATCH", "8")),
                    help="max segments per LLM call within a chapter; a larger chapter is sub-batched")
    ap.add_argument("--context-prev", type=int, default=3,
                    help="segments of previous context when a chapter is sub-batched")
    ap.add_argument("--context-next", type=int, default=3,
                    help="segments of next context when a chapter is sub-batched")
    ap.add_argument("--chapters", default=None,
                    help="manual chapters file (declared time ranges / segment ids); authoritative")
    ap.add_argument("--chapter-mode", choices=["both", "manual", "auto"], default="both",
                    help="both = manual wins + LLM discovers the rest; manual/auto = one source only")
    ap.add_argument("--nonspeech-cut-max", type=float, default=2.0,
                    help="auto-trim AUDIBLE non-speech (no-word) regions up to this many seconds (coughs/"
                         "mumbles); longer ones are flagged not cut (0 = flag only, never auto-cut)")
    ap.add_argument("--nonspeech-min-gap", type=float, default=0.5,
                    help="minimum no-word gap (s) to treat as an audible non-speech region (0 disables the pass)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore cached batch responses in --out/raw and re-call the provider for every batch")
    workspace.add_root_arg(ap)
    ap.add_argument("--out", default=None,
                    help="decisions output dir (default: <root>/out/decisions; a relative path is taken under <root>)")
    args = ap.parse_args()
    global HERE
    HERE = os.path.abspath(args.root)                 # workspace root: read/write <root>/out/...
    if not args.out:
        args.out = workspace.out_dir(HERE, "decisions")
    elif not os.path.isabs(args.out):
        args.out = os.path.join(HERE, args.out)
    if not args.chapters:                              # auto-detect a declared <root>/chapters.json
        default_ch = os.path.join(HERE, "chapters.json")
        args.chapters = default_ch if os.path.exists(default_ch) else None
    elif not os.path.isabs(args.chapters):
        args.chapters = os.path.join(HERE, args.chapters)
    load_env()
    return run_plan_pass(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
