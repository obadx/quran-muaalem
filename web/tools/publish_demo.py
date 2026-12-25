#!/usr/bin/env python3
"""Update quran-transcript in the static web demo and sync the HF Space.

This is the single release command for the browser demo.  It updates the
generated wheel/manifest/schema locally and uploads the app (including the
ignored wheel) to the Hugging Face Static Space.  It never commits or pushes
git; the quran-muaalem/GitHub Pages history is left for you to review.

Usage:
    cd quran-muaalem

    # latest quran-transcript from PyPI + sync HF Space
    uv run --with huggingface_hub python web/tools/publish_demo.py

    # pin a specific version
    uv run --with huggingface_hub python web/tools/publish_demo.py --version 0.12.0

    # update local files only (do not upload to the Space)
    uv run --with huggingface_hub python web/tools/publish_demo.py --skip-space

The HF token is read from HF_TOKEN (or HUGGINGFACE_TOKEN) in the environment,
quran-muaalem/.env, or ../streaming-train/.env.  The token is never printed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from update_quran_transcript import update_quran_transcript

WEB = Path(__file__).resolve().parents[1]
SPACE_README = Path(__file__).with_name("hf_space_README.md")
VERSION_REF_RE = re.compile(
    r"(quran-transcript\s+)[0-9]+(?:\.[0-9]+)+(?:[0-9A-Za-z.+_-]*)?"
)


def update_space_readme_version(version: str) -> None:
    try:
        text = SPACE_README.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    updated, count = VERSION_REF_RE.subn(rf"\g<1>{version}", text)
    if count and updated != text:
        SPACE_README.write_text(updated, encoding="utf-8")
        print(f"  updated Space card version reference -> {version}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--version",
        default=None,
        help="quran-transcript version (default: latest PyPI release)",
    )
    parser.add_argument(
        "--skip-space",
        action="store_true",
        help="Update local web assets only; do not upload to the HF Space.",
    )
    parser.add_argument(
        "--skip-schema",
        action="store_true",
        help="Do not regenerate web/data/moshaf_schema.json.",
    )
    parser.add_argument(
        "--space-id",
        default=None,
        help="Override the Hugging Face Space repo id.",
    )
    args = parser.parse_args()

    print("== Updating quran-transcript web assets ==")
    manifest = update_quran_transcript(
        version=args.version,
        skip_schema=args.skip_schema,
    )
    version = manifest["version"]
    update_space_readme_version(version)

    if not args.skip_space:
        from sync_hf_space import sync_space

        print("\n== Syncing Hugging Face Space ==")
        if args.space_id:
            sync_space(space_id=args.space_id)
        else:
            sync_space()
    else:
        print("\nSkipped HF Space upload (--skip-space).")

    print("\nDone.")
    print(f"  quran-transcript: {version}")
    print(f"  manifest: {WEB / 'data' / 'manifest.json'}")
    print(
        f"  ignored wheel: {WEB / 'data' / manifest['wheel']} "
        "(not tracked by git)"
    )
    print("Git was not touched; review and commit/push when ready:")
    print("  git add web .github/workflows/deploy-web.yml .gitignore")
    print(f'  git commit -m "Update quran-transcript to {version}"')
    print("  git push origin main")
    return 0


if __name__ == "__main__":
    sys.exit(main())
