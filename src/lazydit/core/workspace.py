"""Workspace resolution — the one place that decides where a run's data lives.

Every pipeline stage reads and writes a single *workspace* directory (``<root>/out/...``), kept
separate from where the ``lazydit`` code is installed. The root is chosen, in order, from an explicit
``--root``/``--workspace`` flag, the ``LAZYDIT_ROOT`` environment variable, or the current directory.
This is what lets a project be *any* folder you point at, with the code shipped once as a package.
"""
from __future__ import annotations

import argparse
import os


def default_root() -> str:
    """The workspace root to use when none is given: ``$LAZYDIT_ROOT`` if set, else the current dir."""
    return os.environ.get("LAZYDIT_ROOT") or os.getcwd()


def add_root_arg(ap: argparse.ArgumentParser) -> None:
    """Register the shared ``--root`` (alias ``--workspace``) option on a stage's argparse parser."""
    ap.add_argument("--root", "--workspace", dest="root", default=default_root(),
                    metavar="DIR",
                    help="workspace directory; stages read/write <DIR>/out/... (default: $LAZYDIT_ROOT or cwd)")


def default_lang() -> str:
    """The discourse-profile language to use when none is given: ``$LAZYDIT_LANG`` if set, else ``pt_br``."""
    return os.environ.get("LAZYDIT_LANG") or "pt_br"


def add_lang_arg(ap: argparse.ArgumentParser) -> None:
    """Register the shared ``--lang`` option (which ``config/languages/<lang>.json`` profile to load)."""
    ap.add_argument("--lang", default=default_lang(), metavar="LANG",
                    help="language profile in config/languages (default: $LAZYDIT_LANG or pt_br)")


def out_dir(root: str, *parts: str) -> str:
    """Absolute path under the workspace's ``out/`` tree, e.g. ``out_dir(root, 'asr')`` -> ``<root>/out/asr``."""
    return os.path.join(os.path.abspath(root), "out", *parts)
