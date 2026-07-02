"""codex_cli adapter — uses a locally authenticated OpenAI Codex CLI (`codex exec`) in
non-interactive mode. No OpenAI API key required if Codex is logged in (ChatGPT/Codex subscription).

Transport-layer only: this sends the SAME system/user prompt as every other provider, builds the
SAME schema instruction, and passes the result through the SAME shared validator (self.validate —
validate_plan_batch for the plan pass, swapped to validate_chapter_assign for chapter discovery).
Nothing here knows anything about editorial logic. Override the binary with CODEX_BIN, pick a model
with CODEX_MODEL, and pass extra flags with CODEX_ARGS."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile

from .base import LLMAdapter, SchemaError


def _extract_json(text: str):
    """Peel a single JSON object out of Codex's final message (it may wrap it in prose/fences)."""
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s).strip()
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        raise SchemaError("no JSON object found in Codex output")
    return json.loads(s[i:j + 1])


class CodexCLIAdapter(LLMAdapter):
    """Adapter driving a locally authenticated Codex CLI (`codex exec`) in read-only, non-interactive
    mode. Pure transport: same prompt/schema/validator as every other provider."""
    name = "codex_cli"
    _parse_raw = staticmethod(_extract_json)   # resume: re-parse the saved raw last-message

    def _raw_cache_path(self, call_id):         # codex names its trace .codex.response.json
        return os.path.join(self.trace_dir, f"{call_id}.codex.response.json") if self.trace_dir else None

    def __init__(self):
        """Resolve the codex binary (CODEX_BIN) and optional model/extra args; fail fast if not on PATH."""
        self.bin = os.environ.get("CODEX_BIN", "codex")
        if shutil.which(self.bin) is None:
            raise RuntimeError(f"Codex CLI '{self.bin}' not found on PATH "
                               "(install it and run `codex login`, or set CODEX_BIN to its path)")
        self.model = os.environ.get("CODEX_MODEL", "").strip()       # "" -> Codex's configured default
        self.extra = shlex.split(os.environ.get("CODEX_ARGS", ""))   # shlex so quoted values survive intact

    def _trace_codex(self, call_id, prompt, response_text, stderr, meta):
        """Preserve the EXACT prompt, raw response, stderr, and adapter metadata for this call —
        same instrumentation the Claude adapter gets, with a `.codex.` infix so it never collides."""
        if not self.trace_dir:
            return
        os.makedirs(self.trace_dir, exist_ok=True)
        base = os.path.join(self.trace_dir, call_id)
        open(base + ".codex.prompt.txt", "w", encoding="utf-8").write(prompt or "")
        open(base + ".codex.response.json", "w", encoding="utf-8").write(response_text or "")
        open(base + ".codex.stderr.txt", "w", encoding="utf-8").write(stderr or "")
        json.dump(meta, open(base + ".codex.meta.json", "w", encoding="utf-8"), indent=2,
                  ensure_ascii=False)

    def complete_json(self, call_id, system_text, user_text, schema, expected_short_ids):
        """Run codex exec on the combined prompt (up to 3 attempts), trace each call, and return the
        validated object. Raises RuntimeError if every attempt fails to produce a valid response."""
        # SAME prompt as the Claude adapter — only the invocation wrapper differs.
        prompt = (system_text + "\n\n" + user_text + "\n\nReturn ONLY a JSON object matching this "
                  "JSON schema (no prose, no markdown fences):\n" + json.dumps(schema))
        last = None
        for attempt in range(3):
            with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False) as tf:
                last_msg_path = tf.name
            cmd = [self.bin, "exec", "--color", "never", "--sandbox", "read-only",
                   "--skip-git-repo-check", "--output-last-message", last_msg_path]
            if self.model:
                cmd += ["-m", self.model]
            cmd += self.extra + ["-"]                                # read the prompt from stdin
            meta = {"provider": self.name, "model": self.model or "(codex default)", "cmd": cmd,
                    "attempt": attempt + 1}
            try:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600)
                final = ""
                try:
                    final = open(last_msg_path, encoding="utf-8").read()
                except OSError:
                    pass
                raw = final.strip() or (r.stdout or "")
                meta.update({"returncode": r.returncode,
                             "used_output_last_message": bool(final.strip())})
                self._trace_codex(call_id, prompt, raw, r.stderr, meta)   # raw preserved BEFORE validation
                if r.returncode != 0:
                    last = RuntimeError(f"codex exited {r.returncode}: {(r.stderr or '')[:300]}")
                    continue
                try:
                    return self.validate(_extract_json(raw), expected_short_ids)
                except (SchemaError, json.JSONDecodeError) as ve:    # parse/validation error -> record + retry
                    meta["error"] = str(ve)
                    self._trace_codex(call_id, prompt, raw, r.stderr, meta)
                    last = ve
                    continue
            except Exception as e:                # subprocess/timeout error -> record + retry
                meta["error"] = str(e)
                self._trace_codex(call_id, prompt, "", str(e), meta)
                last = e
                continue
            finally:
                # cover EVERY exit path (return, continue, exception) so the temp last-message file is
                # never leaked — including when subprocess.run itself raises.
                try:
                    os.unlink(last_msg_path)
                except OSError:
                    pass
        raise RuntimeError(f"codex_cli failed after retries for {call_id}: {last}")
