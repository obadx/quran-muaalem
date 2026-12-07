#!/usr/bin/env python3
"""Update the vendored quran-transcript wheel in the static web demo.

This script is intentionally self-contained in the quran-muaalem repository.
It does not depend on the training/export checkout.

What it does:
  1. downloads the exact wheel from PyPI,
  2. verifies the PyPI SHA-256,
  3. relaxes the metadata for Pyodide (numpy/pydantic versions, no Levenshtein),
  4. replaces the old wheel in web/data/,
  5. updates QURAN_TRANSCRIPT_VERSION in web/quran.js,
  6. regenerates web/data/moshaf_schema.json from the new package.

Usage:
    uv run python web/tools/update_quran_transcript.py --version 0.7.2

The schema regeneration needs `uv`; the wheel update itself is stdlib-only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
DATA = WEB / "data"
QURAN_JS = WEB / "quran.js"
DEFAULT_VERSION = "0.7.2"

REPLACEMENTS = {
    "numpy>=2.2.6": "numpy>=2.2",
    "pydantic>=2.12.5": "pydantic>=2.9",
}
DROP_PREFIXES = ("levenshtein",)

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
        entries = {name: zf.read(name) for name in zf.namelist()}

    meta_name = next(n for n in entries if n.endswith(".dist-info/METADATA"))
    lines = entries[meta_name].decode().splitlines()
    new_lines = []
    for line in lines:
        if not line.startswith("Requires-Dist:"):
            new_lines.append(line)
            continue
        requirement = line.split(":", 1)[1].strip()
        if any(requirement.startswith(prefix) for prefix in DROP_PREFIXES):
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
            zf.writestr(name, data)


def update_quran_version(version: str) -> None:
    text = QURAN_JS.read_text(encoding="utf-8")
    pattern = re.compile(
        r'(export const QURAN_TRANSCRIPT_VERSION = ")[^"]+(";)'
    )
    if not pattern.search(text):
        raise SystemExit(
            f"QURAN_TRANSCRIPT_VERSION was not found in {QURAN_JS}; "
            "update quran.js to use this constant first."
        )
    QURAN_JS.write_text(
        pattern.sub(rf'\g<1>{version}\g<2>', text, count=1),
        encoding="utf-8",
    )
    print(f"  quran.js version -> {version}")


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
    payload = result.stdout.strip()
    json.loads(payload)  # validate before replacing the file
    schema_path.write_text(payload + "\n", encoding="utf-8")
    print(f"  wrote {schema_path.relative_to(WEB)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument(
        "--skip-schema",
        action="store_true",
        help="Only update the wheel and the JS version; do not regenerate the schema.",
    )
    args = parser.parse_args()

    version = args.version
    print(f"Fetching quran-transcript {version} from PyPI...")
    url = f"https://pypi.org/pypi/quran-transcript/{version}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "quran-muaalem-web"})
    with urllib.request.urlopen(request, timeout=60) as response:
        metadata = json.load(response)

    wheels = [
        item
        for item in metadata["urls"]
        if item["packagetype"] == "bdist_wheel"
        and item["filename"].endswith("py3-none-any.whl")
    ]
    if len(wheels) != 1:
        raise SystemExit(f"Expected one pure wheel, found: {[w['filename'] for w in wheels]}")
    wheel_meta = wheels[0]
    wheel_name = wheel_meta["filename"]
    expected_sha = wheel_meta["digests"]["sha256"]

    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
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
        print(f"  verified {wheel_name} ({len(data)/1e6:.1f} MB)")

        with zipfile.ZipFile(wheel_path) as zf:
            meta_name = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
            meta = zf.read(meta_name).decode()
        if f"Version: {version}" not in meta:
            raise SystemExit(f"{wheel_name} does not report version {version}")

        relax_wheel_metadata(wheel_path)

        for old in DATA.glob("quran_transcript-*.whl"):
            old.unlink()
            print(f"  removed {old.name}")
        shutil.copy2(wheel_path, DATA / wheel_name)
        print(f"  installed {DATA / wheel_name}")

    update_quran_version(version)
    if not args.skip_schema:
        print("Regenerating Moshaf schema...")
        regenerate_schema(version)
    else:
        print("Skipped Moshaf schema regeneration.")

    print("\nDone. Next:")
    print("  1. Test the app locally.")
    print("  2. Run the oracle / search cases in the browser.")
    print("  3. git add web && git commit -m 'Update quran-transcript to %s'" % version)
    print("  4. git push origin main")


if __name__ == "__main__":
    sys.exit(main())
