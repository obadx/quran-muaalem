# Changelog

All notable changes to Quran Muaalem are documented here.

## [Unreleased]

### Changed

- Updated the project license to the **Quran Muaalem License (QML), Version 1.1**
  (`LicenseRef-QML-1.1`). If you charge for access, you must provide a visible
  **“I cannot pay”** option before requesting payment: immediate access for
  eligible World Bank low-income and lower-middle-income economies, and access
  within 24 hours for everyone else. Copies already distributed under QML 1.0
  retain the rights granted by QML 1.0.
- Added a License FAQ to `README.md` and `README_EN.md`.

## [0.4.0] - 2026-12-05

### ⚠️ Response format update

- `/correct-recitation` now returns `errors` as the direct
  `list[quran_transcript.ReciterError]` from `quran_transcript.explain_error`.
  The local response wrapper was removed.
  - `correctness_type` was renamed to `correctness`.
  - `expected_len` and `predicted_len` are integer fields; `-1` means
    "not applicable". `quran-transcript` may emit an integral float such as
    `1.0` for `predicted_len` in some cases.
  - New `expected_tashkeel` and `predicted_tashkeel` fields.
  - `ref_tajweed_rules`, `inserted_tajweed_rules`,
    `replaced_tajweed_rules`, and `missing_tajweed_rules` are always lists;
    empty lists are returned as `[]`, not `null`.
  - Rule objects now include `description`, `rule_type`, `ph_pivot`,
    `ph_deps`, `uth_pivot`, `uth_deps`, `tag`, and `golden_len`.
  - `rule_type` is an integer `TajweedRuleType` enum value.
- The minimum supported `quran-transcript` version is now `0.7.1`.
- Clients that parse the old `errors` shape must be updated.

### Added

- Python 3.15 added to the CI matrix and package classifiers. Python 3.10–3.15
  are supported and tested.
- `sura_idx` is passed to `quran_phonetizer` in the API and Gradio UI so
  sura-specific rules (for example, `ضَعْفًا` in Ar-Rum) are applied correctly.
- The FastAPI app version now reports `0.4.0`.

### Changed

- Refreshed the full dependency graph and regenerated `uv.lock` with
  Python 3.15-compatible wheels across all direct and transitive dependencies.
  `uv sync --python 3.15` now works from the committed lockfile.
- `uv` resolves Python-version-specific forks where upstream packages do not
  support both ends of the range. For example, Python 3.10 uses PyTorch 2.14
  and NumPy 2.2, while Python 3.15 uses PyTorch 2.15 and NumPy 2.5.
- CI now installs from the committed lockfile with
  `uv sync --locked` for every supported Python version.
- Removed the unused `moviepy` dependency from the `ui` extra. It pins
  `pillow<12`, while Python 3.15 requires Pillow 13 wheels; the Gradio UI does
  not use MoviePy.

### Fixed

- Multipart form values for `madd_alleen_len` no longer produce a `422`.
  Optional `Literal` fields are now handled through
  `get_moshaf_literal_values`.
- The Gradio Moshaf settings tab no longer crashes when an optional `Literal`
  field such as `madd_alleen_len` is present.
- Corrected the Moshaf field name `yaa_athan` to `yaa_ataan` in the
  documentation and API descriptions.
- Malformed or corrupt audio headers are now rejected with `400`/`413`
  instead of causing a huge allocation and a `500`. The app now forwards
  engine errors instead of turning them into `500`s.
- Mobile formats such as M4A/AAC/AMR now fall back to ffmpeg when libsndfile
  cannot read them.
- CPU inference now loads the model in `float32` instead of `bfloat16`.
- Added `librosa` and `soundfile` to the `engine` extra; the engine imports
  both directly.

### Migration from 0.3.x to 0.4.0

| 0.3.x | 0.4.0 |
|-------|-------|
| `errors[].correctness_type` | `errors[].correctness` |
| `errors[].expected_len = null` | `errors[].expected_len = -1` |
| `errors[].predicted_len = null` | `errors[].predicted_len = -1` |
| `errors[].ref_tajweed_rules = null` | `errors[].ref_tajweed_rules = []` |
| `errors[].inserted_tajweed_rules = null` | `errors[].inserted_tajweed_rules = []` |
| `errors[].replaced_tajweed_rules = null` | `errors[].replaced_tajweed_rules = []` |
| `errors[].missing_tajweed_rules = null` | `errors[].missing_tajweed_rules = []` |
| `rules[].correctness_type` | `rules[].correctness` |
| `rules[].tag = null` | `rules[].tag = ""` |
| — | `rules[].description`, `rule_type`, `ph_pivot`, `ph_deps`, `uth_pivot`, `uth_deps` |
| — | `errors[].expected_tashkeel`, `predicted_tashkeel` |

The misspelled `preditected_ph` field is still named `preditected_ph`; it comes
directly from `quran_transcript.ReciterError`.

### Python 3.15 note

The committed `uv.lock` now contains Python 3.15-compatible dependency
versions. Because no single PyTorch/NumPy/SciPy release supports both Python
3.10 and 3.15 with wheels, `uv` selects version-specific forks for each Python
version. Both `uv sync --python 3.10` and `uv sync --python 3.15` are
supported; see `docs/dev/tests.md` for details.
