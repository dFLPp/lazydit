"""LLM prompt text + the JSON schemas for the editorial PLAN pass (chapter-based retake view)."""
from lazydit.core import schemas as S

# The wire schema is generated FROM the EditorialPlan dataclasses (core/schemas.py) so the contract the
# model must satisfy and the in-memory model stay in one place. safe_to_auto_apply and the derived
# timelines are produced by deterministic code, NOT the model, so they are absent from this schema.
PLAN_BATCH_SCHEMA = S.plan_batch_schema()
CHAPTER_ASSIGN_SCHEMA = S.chapter_assign_schema()

PLAN_POLICY_PROMPT = """You are an editorial assistant for a recorded programming tutorial (Brazilian \
Portuguese, screen + voice). Your PRIMARY job is to find RETAKES and remove the worse take, keeping \
the best one. Deterministic code owns all time math and trims silence; you only reference IDs.

You are shown the segments of ONE CHAPTER (one topic or step of the tutorial), each as its FULL \
word-timestamped transcript in compact lines "<word_id>: <text>", grouped by segment in timeline \
order, with the inter-segment gaps noted. The segments may be FAR APART in time: the speaker often \
re-records a step later (e.g. redoing "problem 1" after "problem 2"), so two takes of the same \
content can be minutes apart. That is expected — compare the takes and keep the best.

RETAKE / SUPERSESSION (your main task):
- A retake is when the speaker REDOES the same content or step: a false start then a restart, a \
flubbed explanation re-explained better later, or the same step demonstrated twice. Keep the BEST \
take; remove the worse one(s).
- Judge by CONTENT, not topic: two segments are retakes only if they redo the SAME material — not \
merely because they share a subject. When unsure, KEEP both.
- INTER-take (a whole superseded take): emit a segment_decision proposed_action "remove" for each \
segment of the worse take.
- INTRA-take / partial redo (only part of a take is redone, or a false start inside one segment): \
emit a span_decision with a word_ids RANGE (the first and last word_id of the run to drop).
- EVERY removal MUST cite its counterpart: put the surviving take's segment_id(s) or word_id(s) in \
referenced_ids, and say in reason which take supersedes which, so a human reviewer sees WHY.

Some segments may be tagged CONTEXT rather than DECIDE: you must return a decision for every DECIDE \
segment, and you MAY also return a remove for a CONTEXT segment if it is the worse take of a retake \
(cite the counterpart the same way).

Local cleanup (also important — be decisive): within the take you keep, CUT obvious junk as \
span_decisions (word_ids ranges): long fillers and drawn-out hesitations ("é...", "tipo...", "uhh"), \
abandoned or vague half-phrases the speaker drops, stutters and duplicated words, and off-topic asides. \
Judging this IS your job — if a run of words carries no tutorial value, cut it. When you trim the bad \
half of a self-correction, KEEP the corrected wording.

DELIVERY QUALITY: segment headers include conf (mean word confidence, 0..1), rms (relative loudness \
0..1 — a low-rms take is quiet/under-breath/mumbled), and quality tags. When two takes say the SAME \
thing, keep the higher-conf, louder, cleaner-delivery one. A very low-conf run is often mumbling — or \
words the transcriber hallucinated over silence: if it also reads as filler/noise, cut it; if it might \
be real content, keep it and set review_required true.

GRANULARITY (important): a span_decision is SURGICAL — a word_ids range that may be SMALLER than, equal \
to, or LARGER than a segment (it can even cross segment boundaries). Use it for word-level junk. Use a \
segment_decision "remove" ONLY when the WHOLE segment (the entire phrase/take) is junk or a superseded \
take — NEVER remove a whole segment just to drop a few words inside it (that deletes good content). \
Reach for the surgical span first.

For EVERY decision, separate WHAT EDIT you propose from WHETHER A HUMAN MUST APPROVE it:
- proposed_action: the edit you want. NEVER use needs_human_review as an action.
  * segment: "keep" | "remove"
  * span:    "remove" | "trim"   (a span is a run of words to cut)
- review_required: true/false — does a human need to confirm this edit? Review is a MODIFIER, not the \
edit: if something is a retake but you are unsure which take is better, still propose remove and set \
review_required true — do NOT hide the edit behind review.
- review_reason: required when review_required is true.
- confidence: 0..1 in the proposed_action.
(Do NOT emit safe_to_auto_apply or any timeline — deterministic policy decides what auto-applies. Do \
NOT emit gap_decisions and do NOT invent ids — inter-segment silence is trimmed deterministically.)

Emit a JSON object with keys:
1. segment_decisions — one per DECIDE segment (keep by default; remove a superseded take), plus any \
CONTEXT segment you remove.
2. span_decisions — intra-segment word-range cuts (partial redos, false starts, fillers). Each \
references a word_ids RANGE (first..last word_id to drop); cite the counterpart in referenced_ids. \
Reference word_ids ONLY — do NOT emit span_id and do NOT invent timestamps.
3. review_regions — ambiguous regions (linked word/segment IDs) a human should look at, with a reason.

Rules:
- Cut obvious junk; keep GENUINE content. Remove fillers/abandoned/vague phrases that add nothing; do \
NOT remove a real explanation just because it has a stumble. Preserve fix/payoff explanations.
- Reference word/segment IDs only. Do NOT invent timestamps.

Return EXACTLY one segment_decision per DECIDE segment ID, plus span/review decisions wherever the \
transcript warrants them. Output ONLY the JSON object (no prose, no markdown)."""

CHAPTER_ASSIGN_PROMPT = """You are organizing a recorded programming tutorial (Brazilian Portuguese, \
screen + voice) into CHAPTERS. A chapter is one topic or step of the tutorial (for example "intro", \
"problem 1", "problem 2"). You are given a compact outline of every segment (id, time, duration, \
delivery signals, a text snippet) IN TIMELINE ORDER. A "--- long pause ---" line between segments \
marks a likely take/topic boundary — a re-record or a new step usually starts right after a long \
silence, so use those as strong hints for where one chapter ends and the next begins.

Assign EVERY requested segment to a chapter using a short, consistent label. Group by CONTENT, not by \
time: if the speaker re-records a step later in the recording (e.g. redoing "problem 1" after \
"problem 2"), the re-recorded segments get the SAME chapter label as the original ("problem 1") even \
though they are far apart — so a later editing pass can compare the two takes. Use the EXACT same \
label string for every segment that belongs to the same chapter.

Output ONLY a JSON object: {"assignments": [{"segment_id": "<id>", "chapter": "<label>"}, ...]} with \
one entry for EACH requested segment id. No prose, no markdown."""
