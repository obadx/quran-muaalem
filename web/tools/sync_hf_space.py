#!/usr/bin/env python3
"""Sync the static web app to the Hugging Face Space.

Space:
    https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo
    https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space

Why direct upload instead of a Space build command?
    Hugging Face Static Spaces with ``app_build_command`` currently require
    build credits. This account is on the free plan, so the Space is a
    prebuilt static deployment.

Usage:
    cd quran-muaalem
    set -a; source ../streaming-train/.env; set +a
    uv run --with huggingface_hub python web/tools/sync_hf_space.py

    # only update the card or only update the app
    ... sync_hf_space.py --readme-only
    ... sync_hf_space.py --app-only
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

SPACE_ID = "obadx/muaalem-fastconformer-base-v1-demo"
WEB = Path(__file__).resolve().parents[1]
SPACE_README = Path(__file__).with_name("hf_space_README.md")

APP_PATTERNS = [
    "index.html",
    "app.css",
    "app.js",
    "audio.js",
    "i18n.js",
    "inference.js",
    "pcm-worklet.js",
    "quran.js",
    "coi-serviceworker.js",
    "data/**",
    "fonts/**",
    "vendor/**",
    ".nojekyll",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--readme-only", action="store_true")
    parser.add_argument("--app-only", action="store_true")
    args = parser.parse_args()
    if args.readme_only and args.app_only:
        raise SystemExit("Choose at most one of --readme-only / --app-only")

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit(
            "HF_TOKEN is not set. Source the .env that contains it first."
        )
    api = HfApi(token=token)

    if not args.app_only:
        if not SPACE_README.exists():
            raise SystemExit(f"missing Space card: {SPACE_README}")
        api.upload_file(
            path_or_fileobj=str(SPACE_README),
            path_in_repo="README.md",
            repo_id=SPACE_ID,
            repo_type="space",
            commit_message="Update Space card",
        )
        print(f"updated Space card: {SPACE_ID}")

    if not args.readme_only:
        api.upload_folder(
            repo_id=SPACE_ID,
            repo_type="space",
            folder_path=str(WEB),
            allow_patterns=APP_PATTERNS,
            commit_message="Sync static LiteRT web app",
        )
        print(f"synced app files to: {SPACE_ID}")

    print("Space page: https://huggingface.co/spaces/" + SPACE_ID)
    print(
        "Direct app: "
        "https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space"
    )


if __name__ == "__main__":
    main()
