#!/usr/bin/env python3
"""
main.py: make.fun entrypoint for predicted-crypto-week-02.
Copies PREDICTED.json from MAKEFUN_BOT_DIR (default /bot; fall back to script dir)
to MAKEFUN_OUTPUT_DIR (default /output). Deterministic, no network.
"""

import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    bot_dir_env = os.environ.get("MAKEFUN_BOT_DIR", "").strip()

    source_file = None
    if bot_dir_env:
        candidate = Path(bot_dir_env) / "PREDICTED.json"
        if candidate.is_file():
            source_file = candidate

    if source_file is None:
        default_candidate = Path("/bot/PREDICTED.json")
        if default_candidate.is_file():
            source_file = default_candidate
        else:
            fallback_candidate = script_dir / "PREDICTED.json"
            if fallback_candidate.is_file():
                source_file = fallback_candidate

    if source_file is None:
        sys.stderr.write("Error: PREDICTED.json not found in MAKEFUN_BOT_DIR, /bot, or script directory\n")
        return 1

    output_dir_env = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output").strip()
    output_dir = Path(output_dir_env) if output_dir_env else Path("/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    dest_file = output_dir / "PREDICTED.json"
    shutil.copy2(source_file, dest_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
