# Language profiles

General-purpose, **language-aware** lexicons used by ASR defaults and segmentation through
`language_profile.py`. They exist so the detector *logic* stays video-agnostic: the logic asks
"is this token a discourse marker?" and the answer set lives here, per language.

## Files
- `pt_br.json` — Brazilian Portuguese profile (the default).
- `schema.json` — shape of a profile.
- add `xx_yy.json` for another language; detectors are unchanged. Select it at runtime with
  `lazydit prep --lang xx_yy …` (or `$LAZYDIT_LANG`); the choice is recorded in `out/pipeline.json`.

## What MAY go in a profile
- `asr_language`: the Whisper/ASR language code (e.g. `pt`) used as the ASR default
- generic hesitation/filler/interjection tokens (`é`, `e`, `ã`, `tipo`, …)
- repair pivots (`ou melhor`, `na verdade`, …) and reformulation markers (`ou seja`, `isto é`, …)
- restart/discourse openers (`uma outra coisa`, `agora`, `então`, …) and `discourse_markers`
  (segment-boundary connectives) / `interrupt_cues` (self-interruption cues)
- relation cue lexicons: `amendment_cues`, `problem_cues`, `resolution_cues`, `hesitation_cues`
- self-retraction regex fragments: `self_reference_verbs`, `negation_markers`
- contrast/negation, discard cues, generic stopwords, sentence enders
- numeric thresholds (ratios, durations, word counts) in `params`

## What MUST NOT go in a profile (anti-overfitting)
- video-specific **content nouns**: `índice`, `array`, `hashmap`, `leetcode`, …
- exact/long transcript excerpts from a specific video
- absolute timestamps or segment IDs

The detector logic must never hardcode any of the lexicon entries; it loads them from here. The
`_forbidden_in_any_profile` list in `schema.json` records the anti-overfitting rule a profile must
respect (no video-specific nouns, no transcript excerpts, no absolute timestamps/segment IDs).
