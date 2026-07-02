"""LLM adapter interface for the editorial decision pass.

decide.py is provider-agnostic: it only calls adapter.complete_json(...). Each provider's
logic lives in its own module. All providers return schema-validated decisions (validation in
base.py), reference IDs (never timestamps), and feed the SAME policy filter + evaluator.
"""
from __future__ import annotations


def make_adapter(provider: str, out_dir: str):
    """Construct the adapter for the named provider (manual_json | claude_code_cli | codex_cli |
    anthropic_api). Raises ValueError on an unknown provider."""
    if provider == "manual_json":
        from .manual_json import ManualJSONAdapter
        return ManualJSONAdapter(out_dir)
    if provider == "claude_code_cli":
        from .claude_code_cli import ClaudeCodeCLIAdapter
        return ClaudeCodeCLIAdapter()
    if provider == "codex_cli":
        from .codex_cli import CodexCLIAdapter
        return CodexCLIAdapter()
    if provider == "anthropic_api":
        from .anthropic_api import AnthropicAPIAdapter
        return AnthropicAPIAdapter()
    raise ValueError(f"unknown --llm-provider: {provider}")
