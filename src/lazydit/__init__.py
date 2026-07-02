"""lazydit — AI-assisted, review-first single-track video cut editor.

A conservative offline pipeline (prep) makes a first-pass cut and review flags; an optional LLM pass
(decide) proposes the editorial cut; you finish in the local web studio. The CLI and studio share one
orchestrator (lazydit.cli). Every stage reads/writes a single workspace dir (<root>/out/...), decoupled
from where this code is installed — see lazydit.core.workspace.
"""
__version__ = "0.1.0"
