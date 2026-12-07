# LiteRT web demo

This directory is the complete static app deployed by GitHub Pages:

```text
https://obadx.github.io/quran-muaalem/
```

The `docs/` source is kept in the repository, but it is not deployed anymore.

## Update quran-transcript

The browser installs a vendored, Pyodide-compatible wheel from `data/`.
Do **not** edit the wheel or the generated Moshaf schema by hand.

Use the updater:

```bash
cd quran-muaalem
uv run python web/tools/update_quran_transcript.py --version 0.7.2
```

The script:

1. downloads the exact wheel from PyPI
2. verifies the PyPI SHA-256
3. relaxes metadata for Pyodide:
   - `numpy>=2.2`
   - `pydantic>=2.9`
   - drops the `levenshtein` C-extension dependency
4. removes the old `quran_transcript-*.whl`
5. updates `QURAN_TRANSCRIPT_VERSION` in `web/quran.js`
6. regenerates `web/data/moshaf_schema.json` from the new package

Schema regeneration requires `uv`. If `uv` is unavailable, use:

```bash
uv run python web/tools/update_quran_transcript.py \
  --version 0.7.2 --skip-schema
```

but only if you are certain the Moshaf schema did not change.

## Hugging Face Space

The demo is also published as a free Static Space:

```text
https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo
https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space
```

Hugging Face Static Spaces with a build command currently require build
credits. This account is on the free plan, so the Space is a prebuilt static
upload rather than a build-from-git Space.

Sync the app and the Space card after frontend changes:

```bash
set -a; source ../streaming-train/.env; set +a
uv run --with huggingface_hub python web/tools/sync_hf_space.py
```

The script uploads only the runtime app files; it does not upload
`web/tools/`, this README, or the quran-transcript updater.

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

1. The Quran status shows the new version.
2. Search and error explanation work for a known ayah.
3. The 7:37 normal-madd/idgham case still produces the expected errors.
4. Error cards highlight the verse when clicked.

## Publish

The Pages workflow deploys only `web/`:

```bash
git add web
git commit -m "Update quran-transcript to 0.7.2"
git push origin main
```

The GitHub Actions workflow builds no docs; it uploads `web/` directly.

## Notes

- The wheel is `quran_transcript-<version>-py3-none-any.whl`.
- The browser installs it with `micropip` and `deps: false`; `Levenshtein.py`
  is the pure-Python shim because the C extension is not available in Pyodide.
- `QURAN_TRANSCRIPT_VERSION` in `web/quran.js` is the single source of truth
  used by the status line and wheel path.
- Do not delete `web/tools/` or this README when syncing runtime files from
  another checkout; they are part of the deployment.
- If you also sync runtime files from the app checkout, do that **before**
  running this updater. A runtime sync can replace `web/data/` with the app
  checkout’s older wheel.
