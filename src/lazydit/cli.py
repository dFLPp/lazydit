#!/usr/bin/env python3
"""
lazydit.cli — ONE command-line interface for the whole editor (it also launches the web studio).

The actual stage orchestration lives in `lazydit.pipeline` (shared verbatim with the web studio, so the
CLI and the UI can never drift); this module is purely the argument parser + dispatch.

  lazydit prep   --workspace DIR --src V --start S --end E   # ingest→asr(+Silero VAD)→segment→gaps (deterministic, no LLM)
  lazydit decide --provider codex_cli --batch-size 10        # LLM plan pass (opt-in; uses decide's batch resume)
  lazydit export                                             # lazydit.export.fcpxml -> out/export/{export.fcpxml,sections.json,export.edl}
  lazydit render                                             # fold decisions -> ffmpeg concat -> out/export/final.mp4
  lazydit run    --src V ... --provider codex_cli            # full chain incl. decide
  lazydit serve  --port 8000                                 # launch the web studio

The code ships once as an installed package; a "project" is just a *workspace* directory you point a
stage at with `--root`/`--workspace` (default: $LAZYDIT_ROOT or the current dir).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from lazydit import pipeline as P
from lazydit.core import workspace


def main(argv=None):
    """CLI entry: parse the subcommand (prep/decide/export/render/status/run/serve) and dispatch to pipeline."""
    ap = argparse.ArgumentParser(description="One interface for the whole editor (CLI + web studio).")
    common = argparse.ArgumentParser(add_help=False)
    workspace.add_root_arg(common)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep", parents=[common], help="deterministic chain (no LLM)")
    p.add_argument("--src", required=True); p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=0, help="window end in source seconds (0 = whole video)")
    p.add_argument("--asr-model"); p.add_argument("--asr-device")
    p.add_argument("--asr-vad", choices=["auto", "on", "off"], default=None); workspace.add_lang_arg(p)

    d = sub.add_parser("decide", parents=[common], help="LLM plan pass (opt-in)")
    # provider/batch-size default to None: unset -> decide.py's own defaults+env (LLM_PROVIDER/LLM_BATCH)
    # decide, so the CLI is not a second source of truth that silently drifts from the module.
    d.add_argument("--provider", default=None); d.add_argument("--batch-size", type=int, default=None)
    d.add_argument("--no-resume", action="store_true"); d.add_argument("--claude-args")
    d.add_argument("--context-prev", type=int, default=3); d.add_argument("--context-next", type=int, default=3)
    d.add_argument("--chapters", default=None,
                   help="manual chapters file (declared time ranges / segment ids); default <root>/chapters.json")
    d.add_argument("--chapter-mode", choices=["both", "manual", "auto"], default="both")
    d.add_argument("--nonspeech-cut-max", type=float, default=2.0,
                   help="auto-trim audible no-word junk (coughs/mumbles) up to N seconds; longer = flag only")
    d.add_argument("--nonspeech-min-gap", type=float, default=0.5)

    e = sub.add_parser("export", parents=[common], help="write the Resolve export + sections.json")
    e.add_argument("--timeline", choices=["auto", "proposed"], default="proposed",
                   help="DEFAULT 'proposed' applies ALL the AI's cuts (retakes + speech trims + non-speech); "
                        "'auto' = silence-only, with the AI edits left as review markers")
    sub.add_parser("render", parents=[common], help="render the final cut to out/export/final.mp4")
    sub.add_parser("status", parents=[common], help="print artifact status as JSON")

    r = sub.add_parser("run", parents=[common], help="full chain incl. decide")
    r.add_argument("--src", required=True); r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--end", type=float, default=0, help="window end in source seconds (0 = whole video)")
    r.add_argument("--provider", default=None)
    r.add_argument("--asr-model"); r.add_argument("--asr-device")
    r.add_argument("--asr-vad", choices=["auto", "on", "off"], default=None)
    r.add_argument("--batch-size", type=int, default=None)
    r.add_argument("--context-prev", type=int, default=3); r.add_argument("--context-next", type=int, default=3)
    r.add_argument("--chapters", default=None); r.add_argument("--chapter-mode",
                   choices=["both", "manual", "auto"], default="both")
    r.add_argument("--nonspeech-cut-max", type=float, default=2.0)
    r.add_argument("--nonspeech-min-gap", type=float, default=0.5)
    r.add_argument("--timeline", choices=["auto", "proposed"], default="proposed",
                   help="DEFAULT 'proposed' applies ALL the AI's cuts; 'auto' = silence-only + markers")
    workspace.add_lang_arg(r)

    s = sub.add_parser("serve", parents=[common], help="launch the web studio")
    s.add_argument("--port", type=int, default=8000); s.add_argument("--proxy-scale", type=int)
    s.add_argument("--host", default="127.0.0.1",
                   help="bind address (default loopback); 0.0.0.0 exposes the no-auth studio on the LAN")
    s.add_argument("--allow-unsafe-host", action="store_true",
                   help="required with --host outside loopback; the studio has no authentication")

    args = ap.parse_args(argv)
    if args.cmd == "serve" and args.host not in ("127.0.0.1", "localhost", "::1") \
            and not args.allow_unsafe_host:
        ap.error("--host outside loopback requires --allow-unsafe-host; the studio has no authentication")
    root = os.path.abspath(args.root)
    cfg = vars(args)

    if args.cmd == "prep":
        P.prep(root, cfg)
    elif args.cmd == "decide":
        P.decide(root, cfg)   # cfg already carries claude_args (from --claude-args via vars(args))
    elif args.cmd == "export":
        P.export(root, cfg)
    elif args.cmd == "render":
        P.render(root)
    elif args.cmd == "status":
        print(json.dumps(P.status(root), indent=2, ensure_ascii=False))
    elif args.cmd == "run":
        from lazydit.decide.decide import EXIT_PENDING
        P.prep(root, cfg)
        if P.decide(root, cfg) == EXIT_PENDING:      # answers still pending -> no plan written; do NOT export
            print("decide is pending provider answers — stopping before export (no plan was written). "
                  "Paste the replies and re-run.", file=sys.stderr)
            return 0
        P.export(root, cfg)
    elif args.cmd == "serve":
        from lazydit.studio import server as S
        return S.run(root=root, port=args.port, proxy_scale=args.proxy_scale, host=args.host,
                     allow_unsafe_host=args.allow_unsafe_host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
