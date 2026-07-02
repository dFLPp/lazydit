"""claude_code_cli adapter — uses a locally authenticated Claude Code CLI in headless/print mode.
No Anthropic API key required if Claude Code is already logged in. Validates + retries on malformed
output. Exact flags vary by Claude Code version; override the binary with CLAUDE_CODE_BIN."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess

from .base import LLMAdapter, SchemaError


def _extract_json(stdout: str):
    """Peel the decision/plan JSON object out of Claude Code's stdout, unwrapping the CLI's JSON
    envelope (the "result" string) and any markdown fences. Raises SchemaError if none is found."""
    s = (stdout or "").strip()
    # Claude Code `--output-format json` wraps the reply in an envelope with a "result" string.
    try:
        env = json.loads(s)
        if isinstance(env, dict) and ("decisions" in env or "segment_decisions" in env):
            return env
        if isinstance(env, dict) and isinstance(env.get("result"), str):
            s = env["result"].strip()
    except Exception:
        pass
    s = re.sub(r"^```(?:json)?\s*", "", s).strip()
    s = re.sub(r"\s*```$", "", s).strip()
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        raise SchemaError("no JSON object found in Claude Code output")
    return json.loads(s[i:j + 1])


class ClaudeCodeCLIAdapter(LLMAdapter):
    """Adapter driving a locally authenticated Claude Code CLI in headless/print mode (no API key
    needed when logged in). Pure transport: same prompt/schema/validator as every other provider."""
    name = "claude_code_cli"
    _parse_raw = staticmethod(_extract_json)   # resume: cached stdout is the CLI envelope, not bare JSON

    def __init__(self):
        """Resolve the claude binary (CLAUDE_CODE_BIN) + optional model/extra args; fail fast if not on PATH."""
        self.bin = os.environ.get("CLAUDE_CODE_BIN", "claude")
        if shutil.which(self.bin) is None:
            raise RuntimeError(f"Claude Code CLI '{self.bin}' not found on PATH "
                               "(authenticate Claude Code, or set CLAUDE_CODE_BIN to its path)")
        self.model = os.environ.get("CLAUDE_CODE_MODEL", "").strip()   # "" -> Claude Code's configured default
        # extra args, e.g. "--permission-mode bypassPermissions"; shlex so quoted values survive intact.
        self.extra = shlex.split(os.environ.get("CLAUDE_CODE_ARGS", ""))

    def _trace_fail(self, call_id, prompt, stderr, meta):
        """Preserve the prompt + stderr + metadata for a FAILED attempt (non-zero exit or exception) so a
        failure leaves a trace, mirroring the codex adapter's meta pattern. No response.json is written,
        so the resume cache correctly sees a failed attempt as absent."""
        if not self.trace_dir:
            return
        os.makedirs(self.trace_dir, exist_ok=True)
        base = os.path.join(self.trace_dir, call_id)
        open(base + ".prompt.txt", "w", encoding="utf-8").write(prompt or "")
        open(base + ".stderr.txt", "w", encoding="utf-8").write(stderr or "")
        json.dump(meta, open(base + ".meta.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    def complete_json(self, call_id, system_text, user_text, schema, expected_short_ids):
        """Run the Claude Code CLI on the combined prompt (up to 3 attempts), trace every attempt (raw
        stdout on success, prompt+stderr+meta on failure), and return the validated object. Raises
        RuntimeError if every attempt fails."""
        prompt = (system_text + "\n\n" + user_text + "\n\nReturn ONLY a JSON object matching this "
                  "JSON schema (no prose, no markdown fences):\n" + json.dumps(schema))
        last = None
        for attempt in range(3):
            cmd = [self.bin, "-p", "--output-format", "json"]
            if self.model:
                cmd += ["--model", self.model]
            cmd += self.extra
            meta = {"provider": self.name, "model": self.model or "(claude default)", "cmd": cmd,
                    "attempt": attempt + 1}
            try:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=420)
                if r.returncode != 0:
                    meta.update({"returncode": r.returncode, "error": (r.stderr or "")[:500]})
                    self._trace_fail(call_id, prompt, r.stderr, meta)
                    last = RuntimeError(f"claude exited {r.returncode}: {(r.stderr or '')[:200]}")
                    continue
                self._trace(call_id, prompt, r.stdout)   # raw response preserved BEFORE validation/policy
                return self.validate(_extract_json(r.stdout), expected_short_ids)
            except Exception as e:  # JSON / schema / subprocess errors -> trace + retry
                meta["error"] = str(e)
                self._trace_fail(call_id, prompt, str(e), meta)
                last = e
                continue
        raise RuntimeError(f"claude_code_cli failed after retries for {call_id}: {last}")
