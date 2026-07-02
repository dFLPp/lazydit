#!/usr/bin/env python3
"""
metrics.py — the offline cut-quality metrics library (facade).

The YARDSTICK: standard segmentation / detection metrics so any future redesign of the editorial
decision path can be measured against the same numbers. Nothing here reads files, touches the network,
or imports the production pipeline — every function takes plain Python data (lists of [start, end]
intervals in seconds, or 0/1 boundary sequences) and returns plain floats / dicts.

This module re-exports the two metric families so callers import one stable surface
(`lazydit.eval.metrics.*`):
  * interval / detection metrics — `interval_metrics` (keep_prf, remove_prf, interval_prf, error_rate)
  * boundary / segmentation metrics — `boundary_metrics` (boundary_prf, windowdiff, pk)

Conventions
-----------
* An "interval" is a 2-tuple/list ``(start, end)`` in source seconds with ``start <= end``.
* A "keep-set" is a list of such intervals describing the kept (surviving) timeline.
* A "boundary" is a single point in time (seconds) where the timeline is cut.
* A "segmentation" is a 0/1 sequence over fixed units (e.g. words or frames): a 1 marks a unit
  immediately followed by a segment boundary. This is the representation used by Pk / WindowDiff.
"""
from __future__ import annotations

from lazydit.eval.boundary_metrics import boundary_prf, pk, windowdiff  # noqa: F401
from lazydit.eval.interval_metrics import (  # noqa: F401
    Interval, error_rate, interval_prf, keep_prf, remove_prf)

__all__ = ["Interval", "boundary_prf", "error_rate", "interval_prf",
           "keep_prf", "pk", "remove_prf", "windowdiff"]
