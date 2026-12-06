# API

> ⚠️ **0.4.0 response format update:** `/correct-recitation` now returns
> `errors` as the direct `list[quran_transcript.ReciterError]`.
> `correctness_type` became `correctness`, `expected_len` and `predicted_len`
> are integers (`-1` means not applicable), and the new `expected_tashkeel` /
> `predicted_tashkeel` fields were added. See the
> [changelog](https://github.com/obadx/quran-muaalem/blob/main/CHANGELOG.md).

## Requirements

Install the package with the `engine` extra:

```bash
uv add quran-muaalem[engine]
```

Python 3.10+ is supported; CI tests Python 3.10–3.15.

## Running the servers

Engine (audio → phonemes):

```bash
uv run quran-muaalem-engine
```

It listens on `http://0.0.0.0:8000` and exposes `/predict`, `/health`, and
`/docs`.

App (search, correction, and transcript APIs):

```bash
uv run quran-muaalem-app
```

It listens on `http://0.0.0.0:8001` and exposes:

- `/search`
- `/correct-recitation`
- `/transcript`
- `/health`
- `/docs`

## App settings

Defined in `src/quran_muaalem/app/settings.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `engine_url` | `http://0.0.0.0:8000/predict` | Engine `/predict` URL |
| `host` | `0.0.0.0` | Server bind address |
| `port` | `8001` | Server port |
| `error_ratio` | `0.1` | Allowed search error ratio (0.0–1.0) |
| `max_workers_phonetic_search` | `cpu_count // 2` | Concurrent phonetic search workers |
| `max_workers_phonetization` | `cpu_count // 2` | Concurrent phonetization workers |

## `/correct-recitation`

The response contains the matched Quran span, predicted and reference
phonemes, the matched Uthmani text, and:

- `errors`: direct `list[quran_transcript.ReciterError]` objects from
  `quran_transcript.explain_error`.
- `expected_len` / `predicted_len`: integers; `-1` means not applicable. The
  library may emit an integral float such as `1.0`.
- `expected_tashkeel` / `predicted_tashkeel`: `fatha`, `dama`, `kasra`,
  `skoon`, or `null`.
- `ref_tajweed_rules`, `inserted_tajweed_rules`, `replaced_tajweed_rules`,
  `missing_tajweed_rules`: lists; empty lists are `[]`.
- Each rule contains `name`, `description`, `rule_type` (an integer
  `TajweedRuleType`), `correctness`, `ph_pivot`, `ph_deps`, `tag`,
  `uth_pivot`, `uth_deps`, and `golden_len`.

The matched surah index is passed to `quran_phonetizer` as `sura_idx`, so
sura-specific rules are applied.

For the full Moshaf attributes table and request examples, see
[`README_EN.md`](https://github.com/obadx/quran-muaalem/blob/main/README_EN.md).
