"""anthropic_api adapter — official SDK, structured outputs. Optional (costs API money);
kept as one supported provider, not the only one."""
from __future__ import annotations

import json
import os
import time

from .base import LLMAdapter, SchemaError

MODEL = "claude-opus-4-8"   # fallback when $ANTHROPIC_MODEL is unset


class AnthropicAPIAdapter(LLMAdapter):
    """Adapter using the official Anthropic SDK with structured (json_schema) outputs. Optional
    provider — costs API money — but goes through the same prompt/schema/validator as the others."""
    name = "anthropic_api"

    def __init__(self):
        """Construct the Anthropic client (resolving credentials from the environment/profile) and the
        model ($ANTHROPIC_MODEL, else the pinned default)."""
        import anthropic
        self.client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / auth_token / profile
        self.model = os.environ.get("ANTHROPIC_MODEL", "").strip() or MODEL

    def complete_json(self, call_id, system_text, user_text, schema, expected_short_ids):
        """Stream a schema-constrained completion (up to 3 attempts, system prompt cached across
        batches), trace the raw text, and return the validated object. Retries transient API errors
        (rate-limit / 5xx / connection) with short exponential backoff as well as schema errors; a
        refusal or a 4xx is deterministic and aborts. Raises RuntimeError on failure."""
        import anthropic
        # connection/timeout/rate-limit/5xx are transient -> back off + retry (not just schema errors).
        transient = (anthropic.APIConnectionError, anthropic.APITimeoutError,
                     anthropic.RateLimitError, anthropic.InternalServerError)
        last = None
        for attempt in range(3):
            try:
                with self.client.messages.stream(
                    model=self.model, max_tokens=16000, thinking={"type": "adaptive"},
                    output_config={"effort": "high",
                                   "format": {"type": "json_schema", "schema": schema}},
                    system=[{"type": "text", "text": system_text,
                             "cache_control": {"type": "ephemeral"}}],   # cached across batches
                    messages=[{"role": "user", "content": user_text}],
                ) as stream:
                    msg = stream.get_final_message()
                if getattr(msg, "stop_reason", None) == "refusal":
                    # a refusal is deterministic for this prompt — retrying wastes calls; fail loudly so
                    # the batch is recorded as failed rather than silently producing an empty plan.
                    raise RuntimeError(f"anthropic_api refused to answer {call_id} (stop_reason=refusal)")
                text = next((b.text for b in msg.content if b.type == "text"), "{}")
                self._trace(call_id, system_text + "\n\n" + user_text, text)   # raw preserved before validation
                return self.validate(json.loads(text), expected_short_ids)   # plan pass swaps in the plan validator
            except (json.JSONDecodeError, SchemaError) as e:
                last = e
                continue
            except transient as e:
                last = e
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))   # 0.5s, 1s, 2s
                continue
            except anthropic.APIStatusError as e:
                if getattr(e, "status_code", 0) >= 500:      # other 5xx -> transient
                    last = e
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                    continue
                raise                                        # 4xx (auth/bad request) is deterministic
        raise RuntimeError(f"anthropic_api failed after retries for {call_id}: {last}")
