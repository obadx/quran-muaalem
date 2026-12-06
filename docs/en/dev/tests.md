# Tests

There are two test locations:

- Quran Muaalem: `tests/`
- Quran Transcript: `quran-transcript/tests/`

## Pytest runs

From repo root:

```bash
pytest
```

Optional flag (see `tests/conftest.py`):

```bash
pytest --skip-slow
```

CI runs on Python 3.10–3.15 using `uv sync --locked`, so tests use the committed
`uv.lock`. The lock contains version-specific forks for packages that do not
support both ends of the range in one release, such as PyTorch, NumPy, and
SciPy.

Verify both ends locally:

```bash
uv sync --locked --python 3.10 --extra test --extra engine
uv sync --locked --python 3.15 --extra test --extra engine
```

App tests (require the `engine` extra):

```bash
uv run --extra engine pytest tests/test_app_types.py -q
```

From the `quran-transcript` folder:

```bash
cd quran-transcript
pytest
```

## Note on script‑style tests

Some files under both `tests/` directories are **manual scripts** (they run only under `__main__`). These are useful for exploratory evaluation but are not collected by pytest. If you want them as automated tests, convert them into pytest functions and add fixtures.
