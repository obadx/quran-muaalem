#!/usr/bin/env python3
"""Update the generated quran-transcript assets for the static web demo.

The wheel is generated from PyPI and ignored by git.  The tracked
``web/data/manifest.json`` records the version/wheel consumed by ``web/quran.js``
and lets Git checkouts and the GitHub Pages workflow materialize the wheel
again without committing a 6+ MB binary.

What a full update does:
  1. downloads the exact wheel from PyPI,
  2. verifies the PyPI SHA-256,
  3. relaxes the metadata for Pyodide (numpy/pydantic versions, no Levenshtein),
  4. replaces old ``quran_transcript-*.whl`` files in web/data/,
  5. writes ``web/data/manifest.json``,
  6. regenerates ``web/data/moshaf_schema.json`` from the new package.

Usage:
    # full update to the latest PyPI release
    uv run python web/tools/update_quran_transcript.py

    # pin a version
    uv run python web/tools/update_quran_transcript.py --version 0.12.0

    # materialize the ignored wheel from manifest.json (stdlib-only, used by CI)
    python3 web/tools/update_quran_transcript.py --from-manifest --wheel-only

The schema regeneration needs ``uv``; the wheel materialization is stdlib-only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
DATA = WEB / "data"
MANIFEST = DATA / "manifest.json"

REPLACEMENTS = {
    "numpy>=2.2.6": "numpy>=2.2",
    "pydantic>=2.12.5": "pydantic>=2.9",
}
DROP_PREFIXES = ("levenshtein",)
DEPENDENCY_PATTERNS = ("attrs-*.whl", "fuzzysearch-*.whl", "xmltodict-*.whl")

DEFAULT_MOSHAF = {
    "rewaya": "hafs",
    "madd_monfasel_len": 4,
    "madd_mottasel_len": 4,
    "madd_mottasel_waqf": 4,
    "madd_aared_len": 4,
    "tasheel_or_madd": "madd",
}

SCHEMA_CODE = """
import json
from quran_transcript import MoshafAttributes

DEFAULT_MOSHAF = %s
print(json.dumps(
    {"schema": MoshafAttributes.model_json_schema(), "defaults": DEFAULT_MOSHAF},
    ensure_ascii=False,
))
""" % repr(DEFAULT_MOSHAF)


def record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{name},sha256={digest.decode()},{len(data)}"


def relax_wheel_metadata(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as zf:
        infos = {info.filename: info for info in zf.infolist()}
        entries = {name: zf.read(name) for name in zf.namelist()}

    meta_name = next(n for n in entries if n.endswith(".dist-info/METADATA"))
    lines = entries[meta_name].decode().splitlines()
    new_lines = []
    for line in lines:
        if not line.startswith("Requires-Dist:"):
            new_lines.append(line)
            continue
        requirement = line.split(":", 1)[1].strip()
        if any(
            requirement.lower().startswith(prefix) for prefix in DROP_PREFIXES
        ):
            print(f"  dropped requirement: {requirement}")
            continue
        for old, new in REPLACEMENTS.items():
            if requirement.startswith(old):
                print(f"  relaxed requirement: {requirement} -> {new}")
                requirement = new
                break
        new_lines.append(f"Requires-Dist: {requirement}")
    entries[meta_name] = ("\n".join(new_lines) + "\n").encode()

    record_name = next(n for n in entries if n.endswith(".dist-info/RECORD"))
    record = [
        record_line(name, data)
        for name, data in entries.items()
        if name != record_name and not name.endswith(".pyc")
    ]
    record.append(f"{record_name},,")
    entries[record_name] = ("\n".join(record) + "\n").encode()

    with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            original = infos[name]
            info = zipfile.ZipInfo(filename=name, date_time=original.date_time)
            info.compress_type = original.compress_type
            info.external_attr = original.external_attr
            info.create_system = original.create_system
            info.comment = original.comment
            info.extra = original.extra
            info.internal_attr = original.internal_attr
            zf.writestr(info, data)


def read_manifest() -> dict:
    if not MANIFEST.exists():
        raise SystemExit(f"Missing manifest: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not manifest.get("version") or not manifest.get("wheel"):
        raise SystemExit(f"Invalid manifest (missing version/wheel): {MANIFEST}")
    return manifest


def write_manifest(version: str, wheel_name: str, build: str) -> dict:
    deps: list[str] = []
    for pattern in DEPENDENCY_PATTERNS:
        matches = sorted(p.name for p in DATA.glob(pattern))
        if not matches:
            raise SystemExit(f"Missing vendored dependency matching {pattern} in {DATA}")
        deps.extend(matches)
    if not (DATA / "Levenshtein.py").exists():
        raise SystemExit(f"Missing Levenshtein shim in {DATA}")
    manifest = {
        "wheel": wheel_name,
        "version": version,
        "build": build,
        "deps": deps,
        "levenshtein": "Levenshtein.py",
    }
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"  wrote {MANIFEST.relative_to(WEB)} ({wheel_name})")
    return manifest


def get_pypi_release(version: str | None) -> tuple[str, dict]:
    if version:
        url = f"https://pypi.org/pypi/quran-transcript/{version}/json"
    else:
        url = "https://pypi.org/pypi/quran-transcript/json"
    request = urllib.request.Request(url, headers={"User-Agent": "quran-muaalem-web"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            metadata = json.load(response)
    except Exception as exc:
        raise SystemExit(f"Could not fetch PyPI metadata for {url}: {exc}") from exc
    resolved = metadata["info"]["version"]
    if version and resolved != version:
        raise SystemExit(f"PyPI returned version {resolved}, expected {version}")
    return resolved, metadata


def update_quran_transcript(
    version: str | None = None,
    *,
    skip_schema: bool = False,
    wheel_only: bool = False,
    from_manifest: bool = False,
) -> dict:
    """Materialize the relaxed wheel and update manifest/schema.

    ``from_manifest`` resolves the version (and validates the wheel filename)
    from ``web/data/manifest.json``.  ``wheel_only`` skips writing the manifest
    and regenerating the schema; it is used by CI and Space sync on fresh
    checkouts where the wheel is absent.
    """
    manifest: dict | None = None
    if from_manifest:
        manifest = read_manifest()
        manifest_version = manifest["version"]
        if version and version != manifest_version:
            raise SystemExit(
                f"--version {version} conflicts with manifest version {manifest_version}"
            )
        version = manifest_version

    version, metadata = get_pypi_release(version)
    wheels = [
        item
        for item in metadata["urls"]
        if item["packagetype"] == "bdist_wheel"
        and item["filename"].endswith("py3-none-any.whl")
    ]
    if len(wheels) != 1:
        raise SystemExit(
            f"Expected one pure wheel, found: {[w['filename'] for w in wheels]}"
        )
    wheel_meta = wheels[0]
    wheel_name = wheel_meta["filename"]
    expected_name = f"quran_transcript-{version}-py3-none-any.whl"
    if wheel_name != expected_name:
        raise SystemExit(f"Unexpected wheel filename: {wheel_name} (expected {expected_name})")
    if manifest and manifest.get("wheel") != wheel_name:
        raise SystemExit(
            f"Manifest wheel {manifest.get('wheel')} does not match PyPI {wheel_name}"
        )

    expected_sha = wheel_meta["digests"]["sha256"]
    print(f"Fetching quran-transcript {version} from PyPI...")
    with tempfile.TemporaryDirectory() as tmp:
        wheel_path = Path(tmp) / wheel_name
        with urllib.request.urlopen(
            urllib.request.Request(
                wheel_meta["url"],
                headers={"User-Agent": "quran-muaalem-web"},
            ),
            timeout=120,
        ) as response:
            data = response.read()
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != expected_sha:
            raise SystemExit(
                f"SHA-256 mismatch for {wheel_name}: {actual_sha} != {expected_sha}"
            )
        wheel_path.write_bytes(data)
        print(f"  verified {wheel_name} ({len(data) / 1e6:.1f} MB)")

        with zipfile.ZipFile(wheel_path) as zf:
            meta_name = next(
                n for n in zf.namelist() if n.endswith(".dist-info/METADATA")
            )
            meta = zf.read(meta_name).decode()
        if f"Version: {version}" not in meta.splitlines():
            raise SystemExit(f"{wheel_name} does not report version {version}")

        relax_wheel_metadata(wheel_path)

        for old in DATA.glob("quran_transcript-*.whl"):
            old.unlink()
            print(f"  removed {old.name}")
        installed = DATA / wheel_name
        shutil.copy2(wheel_path, installed)
        print(f"  installed {installed.relative_to(WEB)}")

    build = hashlib.sha256(installed.read_bytes()).hexdigest()[:12]
    result = {
        "wheel": wheel_name,
        "version": version,
        "build": build,
        "deps": [],
        "levenshtein": "Levenshtein.py",
    }
    if wheel_only:
        print(f"Wheel materialized only (build {build}).")
        return result

    if not skip_schema:
        print("Regenerating Moshaf schema...")
        regenerate_schema(version)
    else:
        print("Skipped Moshaf schema regeneration.")

    result = write_manifest(version, wheel_name, build)
    return result


def regenerate_schema(version: str) -> None:
    schema_path = DATA / "moshaf_schema.json"
    command = [
        "uv",
        "run",
        "--no-project",
        "--with",
        f"quran-transcript=={version}",
        "--with",
        "pydantic",
        "python",
        "-c",
        SCHEMA_CODE,
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            "`uv` is required to regenerate the Moshaf schema; "
            "install uv and rerun, or use --skip-schema."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Could not regenerate the Moshaf schema:\n"
            + (exc.stderr or exc.stdout or "").strip()
        ) from exc
    payload = result.stdout.strip()
    json.loads(payload)  # validate before replacing the file
    schema_path.write_text(payload + "\n", encoding="utf-8")
    print(f"  wrote {schema_path.relative_to(WEB)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--version",
        default=None,
        help="quran-transcript version (default: latest PyPI release)",
    )
    parser.add_argument(
        "--from-manifest",
        action="store_true",
        help="Use the version/wheel recorded in web/data/manifest.json.",
    )
    parser.add_argument(
        "--wheel-only",
        action="store_true",
        help="Only materialize the ignored wheel; do not rewrite manifest/schema.",
    )
    parser.add_argument(
        "--skip-schema",
        action="store_true",
        help="Do not regenerate web/data/moshaf_schema.json.",
    )
    args = parser.parse_args()

    manifest = update_quran_transcript(
        version=args.version,
        skip_schema=args.skip_schema,
        wheel_only=args.wheel_only,
        from_manifest=args.from_manifest,
    )
    if not args.wheel_only:
        print(f"\nDone. manifest version: {manifest['version']}")
        print("The generated wheel is ignored by git; manifest.json is tracked.")
        print("To update the demo and sync the HF Space in one command:")
        print("  uv run --with huggingface_hub python web/tools/publish_demo.py")


if __name__ == "__main__":
    sys.exit(main())
