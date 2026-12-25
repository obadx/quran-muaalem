# LiteRT web demo

This directory is the complete static app deployed by GitHub Pages:

```text
https://obadx.github.io/quran-muaalem/
```

The `docs/` source is kept in the repository, but it is not deployed anymore.

## Update quran-transcript (one command)

The browser installs a generated, Pyodide-compatible `quran-transcript` wheel
from `web/data/`. The wheel is **ignored by git**; the tracked
`web/data/manifest.json` records the exact wheel/version used by the app.

Update the demo to the latest PyPI release and sync the Hugging Face Space:

```bash
cd quran-muaalem
uv run --with huggingface_hub python web/tools/publish_demo.py
```

Pin a specific release:

```bash
uv run --with huggingface_hub python web/tools/publish_demo.py --version 0.12.0
```

Update local files without uploading to the Space:

```bash
uv run --with huggingface_hub python web/tools/publish_demo.py \
  --version 0.12.0 --skip-space
```

The command:

1. downloads and SHA-256 verifies the exact PyPI wheel
2. relaxes metadata for Pyodide:
   - `numpy>=2.2`
   - `pydantic>=2.9`
   - drops the `levenshtein` C-extension dependency
3. replaces old `data/quran_transcript-*.whl` files with the generated wheel
4. writes `web/data/manifest.json`
5. updates the Space card's version reference
6. regenerates `web/data/moshaf_schema.json`
7. syncs the runtime app and Space card to Hugging Face (unless `--skip-space`)

It does **not** commit or push git. The GitHub Pages history is left for you to
review. `publish_demo.py` prints the suggested git commands at the end.

The wheel update itself is handled by
`web/tools/update_quran_transcript.py`:

```bash
# full local asset update (starts at latest PyPI)
uv run python web/tools/update_quran_transcript.py --version 0.12.0

# materialize the ignored wheel from manifest.json (stdlib-only)
python3 web/tools/update_quran_transcript.py --from-manifest --wheel-only
```

Schema regeneration requires `uv`. `--from-manifest --wheel-only` is stdlib-only
and is used by the GitHub Pages workflow to rebuild the ignored wheel before
uploading the static artifact. Do not delete `web/data/manifest.json`; without
it neither Pages nor the Space can discover which wheel to materialize.

## Hugging Face Space

The demo is also published as a free Static Space:

```text
https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo
https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space
```

Hugging Face Static Spaces with a build command currently require build
credits. This account is on the free plan, so the Space is a prebuilt static
upload rather than a build-from-git Space.

Sync the app and Space card without changing `quran-transcript`:

```bash
cd quran-muaalem
uv run --with huggingface_hub python web/tools/sync_hf_space.py
```

The sync script:

- uploads runtime files plus `data/**` (including the ignored wheel and
  `data/manifest.json`)
- removes stale `data/quran_transcript-*.whl` files from the Space
- uploads `web/tools/hf_space_README.md` as the Space card
- reads `HF_TOKEN` (or `HUGGINGFACE_TOKEN`) from the environment,
  `quran-muaalem/.env`, or `../streaming-train/.env`, without printing it
- materializes the wheel from `manifest.json` if it is missing locally

It does not upload `web/tools/` or this README. Use `--readme-only` or
`--app-only` to update only one side.

## Test locally

```bash
python3 -m http.server 8765 --directory web
```

Open:

```text
http://127.0.0.1:8765/
```

The first visit registers the COI service worker and reloads once. On a
localhost origin this should enable `crossOriginIsolated` and the 4-thread
model path. If threads are unavailable, open **Settings → Diagnostics** and
check `threadReason`.

Smallest smoke test:

1. The Quran status shows the version from `data/manifest.json`.
2. Search and error explanation work for a known ayah.
3. The 7:37 normal-madd/idgham case still produces the expected errors.
4. Error cards highlight the verse when clicked.

## Publish GitHub Pages

The Pages workflow deploys only `web/` after materializing the ignored wheel:

```bash
git add web .github/workflows/deploy-web.yml .gitignore
git commit -m "Update quran-transcript to <version>"
git push origin main
```

`.github/workflows/deploy-web.yml` runs
`update_quran_transcript.py --from-manifest --wheel-only` before uploading the
artifact, so the generated wheel is present on Pages without being committed.

## Notes

- The wheel is `quran_transcript-<version>-py3-none-any.whl`.
- `.gitignore` ignores `web/data/quran_transcript-*.whl`.
- The browser installs the wheel with `micropip` and `deps: false`;
  `Levenshtein.py` is the pure-Python shim because the C extension is not
  available in Pyodide.
- `web/data/manifest.json` is the single source of truth for the wheel,
  version, build cache-bust token, dependency wheels, and Levenshtein shim.
- Do not delete `web/tools/` or this README when syncing runtime files from
  another checkout; they are part of the deployment.
- If you also sync runtime files from the app checkout, do that **before**
  running the updater. A runtime sync can replace `web/data/` with the app
  checkout's older wheel.
