#!/usr/bin/env python3
"""Download this project's games into environment_files/ (one-time setup).

Timed runs load games OFFLINE, so no network call can land inside a
measurement. That means each game's files must be cached locally first. This
script uses the arc-agi toolkit's NORMAL mode, which downloads a game the first
time it is made.

An ARC API key is optional: put ARC_API_KEY=... in a .env file at the repo root
(free key at https://three.arcprize.org). Without one, the toolkit fetches an
anonymous key.

    uv run python tools/fetch_games.py          # download everything in games.txt
    uv run python tools/fetch_games.py --list   # only show what is cached
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_games():
    games = []
    for line in (ROOT / "games.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            games.append(line)
    return games


def cached_games():
    found = []
    for meta in sorted((ROOT / "environment_files").rglob("metadata.json")):
        try:
            data = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        found.append((data.get("game_id", meta.parent.name),
                      data.get("date_downloaded", "?")))
    return found


def main():
    ap = argparse.ArgumentParser(description="Download or list cached games.")
    ap.add_argument("--list", action="store_true", help="only list cached games")
    args = ap.parse_args()

    # arc_agi reads .env and finds environment_files/ relative to the working
    # directory, the same way run_local.py does when run from the repo root.
    os.chdir(ROOT)
    failed = []
    if not args.list:
        import arc_agi
        arc = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.NORMAL)
        for game in read_games():
            env = arc.make(game)
            print(f"  {game:<14} {'ok' if env is not None else 'FAILED'}")
            if env is None:
                failed.append(game)

    cached = cached_games()
    print(f"\nCached in environment_files/ ({len(cached)}):")
    for game_id, when in cached:
        print(f"  {game_id:<24} downloaded {when}")
    if failed:
        sys.exit(f"\nCould not download: {', '.join(failed)}. "
                 "Check the network connection or ARC_API_KEY.")


if __name__ == "__main__":
    main()
