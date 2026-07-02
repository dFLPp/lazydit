"""manual_json adapter — zero API cost. Writes a paste-ready prompt + schema per batch; on the
next run it imports the JSON you saved and validates it the same way as every other provider."""
from __future__ import annotations

import json
import os

from .base import LLMAdapter


class ManualJSONAdapter(LLMAdapter):
    """Zero-cost adapter: writes a paste-ready prompt + schema per batch and, on a later run, imports
    and validates the JSON reply you saved — same validation as every other provider."""
    name = "manual_json"

    def __init__(self, out_dir):
        """Set up the prompts/ and manual_responses/ directories under out_dir."""
        self.pdir = os.path.join(out_dir, "prompts")
        self.rdir = os.path.join(out_dir, "manual_responses")
        os.makedirs(self.pdir, exist_ok=True)
        os.makedirs(self.rdir, exist_ok=True)

    def complete_json(self, call_id, system_text, user_text, schema, expected_short_ids):
        """If the saved reply for this batch exists, validate and return it; otherwise write the
        prompt + schema for pasting and return None to signal the batch is still pending."""
        rpath = os.path.join(self.rdir, f"{call_id}.json")
        if os.path.exists(rpath):
            # self.validate defaults to validate_plan_batch; the chapter-discovery pass swaps in
            # validate_chapter_assign — so a saved reply is checked against whichever pass is running.
            return self.validate(json.load(open(rpath, encoding="utf-8")), expected_short_ids)
        # not answered yet -> write the prompt + schema and signal "pending"
        json.dump(schema, open(os.path.join(self.pdir, f"{call_id}.schema.json"), "w",
                               encoding="utf-8"), indent=2)
        save_to = os.path.join(self.rdir, f"{call_id}.json")   # the actual workspace path to save the reply
        prompt = (
            f"<!-- Paste EVERYTHING below into your LLM. Save the JSON reply to\n"
            f"     {save_to}\n"
            f"     then re-run `lazydit decide --provider manual_json` to import it. -->\n\n"
            f"# SYSTEM\n{system_text}\n\n"
            f"# TASK\n{user_text}\n\n"
            f"# OUTPUT FORMAT\n"
            f"Return ONLY a JSON object (no prose, no markdown fences) matching {call_id}.schema.json — "
            f"one decision per requested segment ID. Reference IDs (segment_id / span_id / word_ids / "
            f"gap_id); NEVER write timestamps.\n")
        open(os.path.join(self.pdir, f"{call_id}.md"), "w", encoding="utf-8").write(prompt)
        return None
