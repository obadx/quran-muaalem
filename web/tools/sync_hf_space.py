#!/usr/bin/env python3
"""Sync the static web app to the Hugging Face Space.

Space:
    https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo
    https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space

Why direct upload instead of a Space build command?
    Hugging Face Static Spaces with ``app_build_command`` currently require
    build credits. This account is on the free plan, so the Space is a
    prebuilt static deployment.

The generated quran-transcript wheel is ignored by git but still uploaded to
the Static Space (along with data/manifest.json).  If it is missing locally it
is materialized from the tracked manifest before upload.

Usage:
    cd quran-muaalem
    uv run --with huggingface_hub python web/tools/sync_hf_space.py

    # only update the card or only update the app
    ... sync_hf_space.py --readme-only
    ... sync_hf_space.py --app-only

HF_TOKEN (or HUGGINGFACE_TOKEN) is read from the environment,
quran-muaalem/.env, or ../streaming-train/.env.  It is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SPACE_ID = "obadx/muaalem-fastconformer-base-v1-demo"
WEB = Path(__file__).resolve().parents[1]
DATA = WEB / "data"
MANIFEST = DATA / "manifest.json"
SPACE_README = Path(__file__).with_name("hf_space_README.md")
TOKEN_ENV_FILES = (
    WEB.parent / ".env",
    WEB.parent.parent / "streaming-train" / ".env",
)
TOKEN_KEYS = ("HF_TOKEN", "HUGGINGFACE_TOKEN")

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


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key.strip()] = value
    return values


def get_token() -> str:
    for key in TOKEN_KEYS:
        token = os.environ.get(key, "").strip()
        if token:
            return token
    for env_file in TOKEN_ENV_FILES:
        values = read_env_file(env_file)
        for key in TOKEN_KEYS:
            token = values.get(key, "").strip()
            if token:
                return token
    raise SystemExit(
        "HF_TOKEN is not set. Add it to the environment, quran-muaalem/.env, "
        "or ../streaming-train/.env."
    )


def load_manifest() -> dict:
    if not MANIFEST.exists():
        raise SystemExit(f"Missing manifest: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not isinstance(manifest.get("wheel"), str) or not manifest["wheel"]:
        raise SystemExit(f"Invalid manifest (missing wheel): {MANIFEST}")
    if "/" in manifest["wheel"] or "\\" in manifest["wheel"]:
        raise SystemExit(f"Invalid wheel filename in manifest: {manifest['wheel']}")
    return manifest


def ensure_wheel(manifest: dict) -> Path:
    wheel_path = DATA / manifest["wheel"]
    if not wheel_path.exists():
        print(f"Materializing ignored wheel {manifest['wheel']} from manifest...")
        from update_quran_transcript import update_quran_transcript

        update_quran_transcript(
            version=manifest.get("version"),
            wheel_only=True,
            from_manifest=True,
        )
    if not wheel_path.exists():
        raise SystemExit(f"Wheel was not materialized: {wheel_path}")
    return wheel_path


def sync_space(
    *,
    space_id: str = SPACE_ID,
    readme_only: bool = False,
    app_only: bool = False,
    token: str | None = None,
) -> None:
    if readme_only and app_only:
        raise SystemExit("Choose at most one of --readme-only / --app-only")

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required. Run with:\n"
            "  uv run --with huggingface_hub python web/tools/sync_hf_space.py"
        ) from exc

    if not app_only and not SPACE_README.exists():
        raise SystemExit(f"missing Space card: {SPACE_README}")

    api = HfApi(token=token or get_token())

    if not readme_only:
        manifest = load_manifest()
        ensure_wheel(manifest)
        api.upload_folder(
            folder_path=str(WEB),
            repo_id=space_id,
            repo_type="space",
            allow_patterns=APP_PATTERNS,
            ignore_patterns=["**/__pycache__/**"],
            commit_message="Sync static LiteRT web app",
        )
        print(f"synced app files to: {space_id}")

        remote_files = api.list_repo_files(repo_id=space_id, repo_type="space")
        stale_wheels = [
            path
            for path in remote_files
            if path.startswith("data/quran_transcript-")
            and path.endswith(".whl")
            and path.rsplit("/", 1)[-1] != manifest["wheel"]
        ]
        for path in stale_wheels:
            api.delete_file(
                path_in_repo=path,
                repo_id=space_id,
                repo_type="space",
                commit_message=f"Remove stale wheel {path.rsplit('/', 1)[-1]}",
            )
            print(f"removed stale Space wheel: {path}")

    if not app_only:
        api.upload_file(
            path_or_fileobj=str(SPACE_README),
            path_in_repo="README.md",
            repo_id=space_id,
            repo_type="space",
            commit_message="Update Space card",
        )
        print(f"updated Space card: {space_id}")

    slug = space_id.replace("/", "-").replace("_", "-")
    print(f"Space page: https://huggingface.co/spaces/{space_id}")
    print(f"Direct app: https://{slug}.static.hf.space")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space-id", default=SPACE_ID)
    parser.add_argument("--readme-only", action="store_true")
    parser.add_argument("--app-only", action="store_true")
    args = parser.parse_args()
    if args.readme_only and args.app_only:
        raise SystemExit("Choose at most one of --readme-only / --app-only")

    sync_space(
        space_id=args.space_id,
        readme_only=args.readme_only,
        app_only=args.app_only,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
