#!/usr/bin/env python3
"""
plan.py — the timeline evaluator. Scores the derived TIMELINE (keep-intervals) + review_regions
against a ground-truth annotation, not whole-segment labels. This is what lets inter-segment gap
silence count as removed, and what lets intra-segment span trims register.

Accepts either a full EditorialPlan (--plan) or the legacy per-segment decisions (--decisions, mapped
to a segment-only plan) so the FIRST LLM output can be re-scored with no new LLM call.

The ground-truth annotation is read ONLY here.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

from lazydit.core import schemas as S  # noqa: E402
from lazydit.core import workspace  # noqa: E402
from lazydit.decide import plan as PL  # noqa: E402
# shared per-region grading thresholds (same numbers the segment-label scorer uses)
from lazydit.eval.schemas import (BEAT_MAX_REMOVED, JUNK_MIN_REMOVED, KEEP_MAX_REMOVED,  # noqa: E402
                               REMOVE_MIN_REMOVED)


def mmss(t):
    """Seconds -> "M:SS" stamp for region labels in the report (clamped non-negative)."""
    t = max(0.0, float(t)); return f"{int(t // 60)}:{int(t % 60):02d}"


def load_annotation(path):
    """Load the ground-truth annotation; returns (raw, default_boundary_tolerance_s)."""
    raw = json.load(open(path, encoding="utf-8"))
    tol = float(raw.get("default_boundary_tolerance_s", 1.5))
    return raw, tol


def score_timeline(K, reviews, seg_iv, raw):
    """Score one keep-interval timeline K against the annotation. Returns a result dict."""
    Kc = [[k["start"], k["end"]] for k in K]

    def removed_fraction(a, b, tol):
        """Fraction of [a,b] NOT covered by any keep-interval (shrunk by tol per side when long)."""
        dur = b - a
        a2, b2 = (a + tol, b - tol) if dur > 2 * tol else (a, b)
        eff = max(1e-9, b2 - a2)
        return 1.0 - PL.overlap_len(Kc, a2, b2) / eff

    def flagged(a, b):
        """True if any review_region overlaps [a,b], directly or via a linked segment id."""
        for rr in reviews:
            if rr.get("start") is not None and rr.get("end") is not None and max(a, rr["start"]) < min(b, rr["end"]):
                return True
            for lid in rr.get("linked_ids", []):
                s, e = seg_iv.get(str(lid).split("/")[-1], (None, None))
                if s is not None and max(a, s) < min(b, e):
                    return True
        return False

    def acceptable_ok(c, tol):
        """Ambiguous passes if the timeline realizes ANY acceptable_outcome
        (all its 'remove' intervals removed AND all its 'keep' intervals preserved)."""
        for o in c.get("acceptable_outcomes", []):
            if (all(removed_fraction(x["start"], x["end"], tol) >= REMOVE_MIN_REMOVED for x in o.get("remove", []))
                    and all(removed_fraction(x["start"], x["end"], tol) <= KEEP_MAX_REMOVED for x in o.get("keep", []))):
                return True
        return False

    cases, n_pass = [], 0
    false_removals = missed_removals = amb_total = amb_handled = review_total = review_handled = 0
    for c in raw.get("cases", []):
        r = c["region"]; a, b = r["start"], r["end"]; tol = float(c.get("boundary_tolerance_s", 1.5))
        exp = c["expectation"]
        # removal_candidate_span (if present) is the authoritative cut target for remove/review scoring
        rc = c.get("removal_candidate_span")
        ra, rb = (rc["start"], rc["end"]) if rc else (a, b)
        rem = removed_fraction(ra, rb, tol) if exp in ("remove", "review") else removed_fraction(a, b, tol)
        passed, failure = True, None
        if exp == "keep":
            if rem > KEEP_MAX_REMOVED:
                passed, failure = False, "FALSE_REMOVAL"; false_removals += 1
        elif exp == "remove":
            if rem < REMOVE_MIN_REMOVED:
                passed, failure = False, "MISSED_REMOVAL"; missed_removals += 1
        elif exp == "review":
            # a real but review-required edit — the system must FLAG the region (not silently auto-cut)
            review_total += 1
            if flagged(a, b):
                review_handled += 1
            else:
                passed, failure = False, "REVIEW_NOT_FLAGGED"
        elif exp == "ambiguous":
            amb_total += 1
            beat_lost = any(removed_fraction(x["start"], x["end"], tol) > BEAT_MAX_REMOVED
                            for x in c.get("required_semantic_beats", []))
            # losing a required beat fails the case on EITHER path — flagging-for-review and the
            # acceptable-alternative outcome both still have to preserve the mandatory content.
            if (flagged(a, b) or acceptable_ok(c, tol)) and not beat_lost:
                amb_handled += 1
            else:
                passed, failure = False, "AMBIGUOUS_FORCED"
        n_pass += passed
        cases.append({"region": f"{mmss(a)}-{mmss(b)}", "label": r.get("label", ""),
                      "expectation": exp, "removed_fraction": round(rem, 3),
                      "passed": passed, "failure": failure})

    beats = [{"region": f"{mmss(x['start'])}-{mmss(x['end'])}", "label": x.get("label", ""),
              "removed_fraction": round(removed_fraction(x["start"], x["end"], 1.5), 3),
              "preserved": removed_fraction(x["start"], x["end"], 1.5) <= BEAT_MAX_REMOVED}
             for x in raw.get("required_semantic_beats", [])]
    junk = [{"region": f"{mmss(x['start'])}-{mmss(x['end'])}", "label": x.get("label", ""),
             "removed_fraction": round(removed_fraction(x["start"], x["end"], 1.5), 3),
             "removed": removed_fraction(x["start"], x["end"], 1.5) >= JUNK_MIN_REMOVED}
            for x in raw.get("forbidden_junk", [])]
    # protect_span — collected from all cases, preserved like required beats. Scored globally so a
    # single over-removal is NOT double-counted against the adjacent keep case's n_pass.
    protects = []
    for c in raw.get("cases", []):
        for ps in (c.get("protect_span") or []):
            protects.append({"region": f"{mmss(ps['start'])}-{mmss(ps['end'])}", "label": ps.get("label", ""),
                             "removed_fraction": round(removed_fraction(ps["start"], ps["end"], 1.5), 3),
                             "preserved": removed_fraction(ps["start"], ps["end"], 1.5) <= KEEP_MAX_REMOVED})
    # topic_context_window — context only, NEVER a removal target. Reported, not scored.
    topics = [{"region": f"{mmss(tw['region']['start'])}-{mmss(tw['region']['end'])}",
               "label": tw["region"].get("label", ""),
               "removed_fraction": round(removed_fraction(tw["region"]["start"], tw["region"]["end"], 1.5), 3)}
              for tw in raw.get("topic_context_windows", [])]
    bp = sum(1 for x in beats if x["preserved"]); jr = sum(1 for x in junk if x["removed"])
    pp = sum(1 for x in protects if x["preserved"])
    verdict = "PASS" if (n_pass == len(cases) and bp == len(beats) and jr == len(junk)
                         and pp == len(protects) and false_removals == 0) else "FAIL"
    summary = (f"{n_pass}/{len(cases)} cases; {bp}/{len(beats)} beats preserved; "
               f"{jr}/{len(junk)} junk removed; {pp}/{len(protects)} protects preserved; "
               f"{amb_handled}/{amb_total} ambiguous handled; {review_handled}/{review_total} review flagged")
    return {"verdict": verdict, "summary": summary, "n_cases": len(cases), "n_pass": n_pass,
            "false_removals": false_removals, "missed_removals": missed_removals,
            "ambiguous_handled": amb_handled, "ambiguous_total": amb_total,
            "review_flagged": review_handled, "review_total": review_total,
            "required_beats_preserved": bp, "required_beats_total": len(beats),
            "junk_removed": jr, "junk_total": len(junk),
            "protects_preserved": pp, "protects_total": len(protects),
            "n_keep_intervals": len(Kc),
            "cases": cases, "beats": beats, "junk": junk, "protects": protects, "topics": topics}


def _report_md(title, res, n_iv):
    """Render one scored timeline's result dict as a Markdown section (verdict, case table,
    tallies, protect-span violations, topic windows). Returns the joined string."""
    L = [f"# {title} — {'✅ '+res['verdict'] if res['verdict']=='PASS' else '❌ '+res['verdict']}",
         "", f"> Timeline: {n_iv} keep-intervals. **{res['summary']}**", "",
         "| region | expected | removed | result | note |", "| --- | --- | --- | --- | --- |"]
    for c in res["cases"]:
        L.append(f"| {c['region']} | {c['expectation']} | {c['removed_fraction']:.0%} | "
                 f"{'✅' if c['passed'] else '❌ '+c['failure']} | {c['label']} |")
    L += ["", f"required beats preserved: {res['required_beats_preserved']}/{res['required_beats_total']}; "
          f"junk removed: {res['junk_removed']}/{res['junk_total']}; "
          f"protects preserved: {res.get('protects_preserved', 0)}/{res.get('protects_total', 0)}; "
          f"false removals: {res['false_removals']}; missed removals: {res['missed_removals']}; "
          f"ambiguous: {res['ambiguous_handled']}/{res['ambiguous_total']}; "
          f"review flagged: {res.get('review_flagged', 0)}/{res.get('review_total', 0)}"]
    viol = [p for p in res.get("protects", []) if not p["preserved"]]
    if viol:
        L += ["", "**protect_span violations (over-removal of must-keep speech):**"]
        L += [f"- {p['region']} removed {p['removed_fraction']:.0%} — {p['label']}" for p in viol]
    if res.get("topics"):
        L += ["", "topic_context_windows (context only — never a removal target):"]
        L += [f"- {t['region']} removed {t['removed_fraction']:.0%} — {t['label']}" for t in res["topics"]]
    return "\n".join(L)


def main():
    """CLI entry: load a plan (or legacy decisions), score its timeline(s) against the annotation,
    and write evaluation_result.json + evaluation_report.md. Handles dual AUTO/PROPOSED plans."""
    ap = argparse.ArgumentParser()
    workspace.add_root_arg(ap)
    ap.add_argument("--plan")
    ap.add_argument("--decisions")
    ap.add_argument("--annotation", default=None, help="ground-truth annotation (default <root>/annotations/annotated_example.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    annotation = args.annotation or os.path.join(args.root, "annotations/annotated_example.json")

    ctx = PL.load_ctx(args.root)            # read the workspace's out/ artifacts
    if args.plan:
        pd = json.load(open(args.plan, encoding="utf-8"))
        plan = S.EditorialPlan.from_dict(pd)
        # "carries both timelines" must be read from the raw dict — the typed defaults are [].
        has_dual = pd.get("auto_keep_intervals") is not None and pd.get("proposed_keep_intervals") is not None
    elif args.decisions:
        plan = PL.legacy_decisions_to_plan(json.load(open(args.decisions, encoding="utf-8")))
        has_dual = False
    else:
        raise SystemExit("need --plan or --decisions")

    raw, _ = load_annotation(annotation)
    reviews = [asdict(r) for r in plan.review_regions]   # score_timeline reads review dicts
    seg_iv = {s["id"].split("/")[-1]: (s["start"], s["end"]) for s in ctx["segs"]}

    # if the plan carries both timelines, score AUTO and PROPOSED separately.
    if has_dual:
        autoK = [asdict(k) for k in plan.auto_keep_intervals]
        propK = [asdict(k) for k in plan.proposed_keep_intervals]
        auto = score_timeline(autoK, reviews, seg_iv, raw)
        prop = score_timeline(propK, reviews, seg_iv, raw)
        gained = [cp["region"] for ca, cp in zip(auto["cases"], prop["cases"])
                  if (not ca["passed"]) and cp["passed"]]
        lost = [cp["region"] for ca, cp in zip(auto["cases"], prop["cases"])
                if ca["passed"] and (not cp["passed"])]
        res = {"mode": "dual", "label": args.label,
               "auto_verdict": auto["verdict"], "proposed_verdict": prop["verdict"],
               "auto_summary": auto["summary"], "proposed_summary": prop["summary"],
               "diff": {"cases_pass_auto": auto["n_pass"], "cases_pass_proposed": prop["n_pass"],
                        "junk_removed_auto": auto["junk_removed"], "junk_removed_proposed": prop["junk_removed"],
                        "false_removals_auto": auto["false_removals"], "false_removals_proposed": prop["false_removals"],
                        "newly_passing_in_proposed": gained, "regressions_in_proposed": lost},
               "auto": auto, "proposed": prop}
        json.dump(res, open(os.path.join(args.out, "evaluation_result.json"), "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)
        md = [f"# Timeline Evaluation (AUTO vs PROPOSED) — {args.label}", "",
              f"> **AUTO** (only safe_to_auto_apply cuts): {'✅ ' if auto['verdict']=='PASS' else '❌ '}{auto['summary']}",
              f"> **PROPOSED** (all proposed cuts incl. review-required): {'✅ ' if prop['verdict']=='PASS' else '❌ '}{prop['summary']}",
              f"> newly passing under PROPOSED: {gained or 'none'}; regressions: {lost or 'none'}", "",
              _report_md("AUTO timeline", auto, len(autoK)), "", "---", "",
              _report_md("PROPOSED timeline", prop, len(propK))]
        open(os.path.join(args.out, "evaluation_report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
        print(f"[{args.label}] AUTO {auto['verdict']} ({auto['summary']}) | "
              f"PROPOSED {prop['verdict']} ({prop['summary']})")
        return

    # single-timeline (back-compat: synthetic / legacy re-score / --decisions)
    keep_iv = PL.derive_keep_intervals(plan, ctx)
    json.dump({"keep_intervals": keep_iv}, open(os.path.join(args.out, "derived_keep_intervals.json"),
                                                "w", encoding="utf-8"), indent=2)
    res = score_timeline(keep_iv, reviews, seg_iv, raw)
    res["label"] = args.label
    json.dump(res, open(os.path.join(args.out, "evaluation_result.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    open(os.path.join(args.out, "evaluation_report.md"), "w", encoding="utf-8").write(
        _report_md(f"Timeline Evaluation — {args.label or os.path.basename(args.out)}", res, len(keep_iv)) + "\n")
    print(f"[{args.label}] {res['verdict']} — {res['summary']}  (keep-intervals: {len(keep_iv)})")


if __name__ == "__main__":
    main()
