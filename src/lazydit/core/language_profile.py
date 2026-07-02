#!/usr/bin/env python3
"""language_profile.py — load the per-language discourse profile used by segmentation + ASR.

Now that editorial judgment (disfluency / repair detection) is the LLM's job, the only
language-specific config the deterministic pipeline needs is (a) the ASR language code and (b) the
discourse-marker lexicon `segment.py` uses to split idea-units. Both come from
`config/languages/<lang>.json`, so the segmentation logic itself stays language-agnostic.
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "config", "languages")


def norm(t: str) -> str:
    """Lowercase a token and strip everything but letters/digits (accents kept)."""
    return re.sub(r"[^0-9a-zà-ÿ]", "", str(t).lower())


def _cue_set(items):
    """Normalize each phrase to a space-joined string of normalized tokens, for cue matching against a
    normalized transcript (e.g. 'na verdade', 'então')."""
    out = set()
    for s in items or []:
        joined = " ".join(t for t in (norm(x) for x in str(s).split()) if t)
        if joined:
            out.add(joined)
    return out


class LanguageProfile:
    """A language's profile: the ASR language code + the discourse-marker lexicon `segment.py` uses to
    split idea-units (the only consumers now that disfluency detection is the LLM's job)."""

    def __init__(self, d: dict):
        """Parse the per-language config dict; ignores any extra keys (older configs may carry the
        now-unused disfluency lexicons)."""
        self.lang = d.get("language", "?")
        self.name = d.get("name", self.lang)   # human label from config; for inspection only, not read by the pipeline
        self.asr_language = d.get("asr_language") or self.lang.split("_")[0]
        self.discourse_markers = _cue_set(d.get("discourse_markers", []))


def load_profile(lang: str = "pt_br") -> LanguageProfile:
    """Load and parse config/languages/<lang>.json into a LanguageProfile."""
    path = os.path.join(CONFIG_DIR, f"{lang}.json")
    return LanguageProfile(json.load(open(path, encoding="utf-8")))
