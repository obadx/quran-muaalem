---
title: Quran Muaalem — LiteRT Streaming Demo
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
short_description: On-device streaming Quran recitation demo
models:
  - obadx/muaalem-fastconformer-base-v1
tags:
  - quran
  - litert
  - streaming
  - arabic
  - speech
  - browser
  - fastconformer
header: mini
fullWidth: true
pinned: true
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
license: other
license_name: qml-1.0
license_link: https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/LICENSE
---

# Quran Muaalem — On-device LiteRT Demo

**Open the full-screen app:**

- [Direct app URL](https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space)
- [Space page](https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo)
- [GitHub Pages mirror](https://obadx.github.io/quran-muaalem/)

This Space is the browser build of
[`muaalem-fastconformer-base-v1`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1).
It runs entirely on the visitor's device:

1. The microphone streams raw PCM into the browser.
2. LiteRT.js runs the exported streaming int8 FastConformer.
3. Greedy CTC decoding emits phonemes while you recite.
4. quran-transcript 0.12.0 runs in Pyodide, searches the Quran phoneme index,
   and explains recitation errors.
5. Error spans can be highlighted in the Uthmani verse.

No audio is uploaded to a server.

## Links

| Resource | Link |
|---|---|
| Model card | https://huggingface.co/obadx/muaalem-fastconformer-base-v1 |
| Web app source | https://github.com/obadx/quran-muaalem |
| Training/export code | https://github.com/obadx/prepare-quran-dataset |
| Paper | https://arxiv.org/abs/2509.00094 |
| GitHub Pages demo | https://obadx.github.io/quran-muaalem/ |

## Device notes

- **Android Chrome 114+** can use the 4-thread LiteRT WASM path.
- **iPhone/iPad Safari** currently runs on **1 thread** because LiteRT's
  threaded WASM build requires relaxed SIMD, which Safari does not support.
- The app exposes a **Diagnostics** panel under settings with the exact
  cross-origin isolation, thread, service-worker, and microphone status.
- If the Space iframe restricts the microphone, use the direct app URL above.
- The microphone needs a secure HTTPS context; both Space and GitHub Pages
  provide one.

## What the model does

FastConformer with a multi-level CTC head. This release is trained and
validated on the **phonemes CTC head only**. The other 10 CTC heads exist in
the exported graph but are **not part of this release** and should not be
relied upon. All PER figures below are phonemes-level metrics.

The exported LiteRT files are **full streaming graphs**; there is no offline
model in this demo. The caller keeps attention/convolution caches between
chunks.

### Streaming geometry

- processor chunk: **8,560 samples + 120 front pad = 8,680 samples**
- processor output: **55 mel frames**
- middle chunks keep **52 frames**, advance **8,320 samples**
- first model chunk: **8 zero frames + 49 real frames**
- steady state: **5-frame overlap + 52 new frames**
- model input: **57 mel frames**
- encoder output: **13 frames per step**
- ASR model: int8 weights, 4 LiteRT/WASM threads on supported browsers
- processor: fp32, 1 thread

### qdat benchmark (159 samples)

| Decoder | int8 avg PER | int8 micro PER |
|---|---:|---:|
| greedy | 0.0597 | 0.0578 |
| beam-30 | 0.0582 | 0.0563 |

The int8 model matches the fp32 decoded output exactly on 142/159 samples for
greedy decoding, and has average frame agreement 0.9836 versus PyTorch.

Full details:
[`STREAMING_ANALYSIS.md`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/STREAMING_ANALYSIS.md)
and
[`LITERT_STREAMING.md`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/LITERT_STREAMING.md).

## Limitations

- Arabic Quranic recitation only.
- The model can make mistakes and is not a substitute for a qualified,
  authorized teacher.
- Recitation correction expects a correct start and stop; use no more than one
  stop within the same segment. Live correction while reciting is future work,
  in shaa Allah.
- The final mel frame of a short final audio chunk has a fixed-window edge
  artifact in the LiteRT processor.

## License

This demo and the model are released under the **Quran Muaalem License (QML),
Version 1.0** — Apache 2.0 plus additional conditions. Commercial use is
permitted under those conditions. See
[`LICENSE`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/LICENSE)
and
[`NOTICE`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/NOTICE).

### AI advisory / إشعار الذكاء الاصطناعي

**English:** This Quranic Teacher is an artificial-intelligence model that may
make mistakes. It is intended for assistance only and must not be relied upon.
It is not a replacement for a proficient, authorized teacher, because the Quran
is only received through oral transmission (mushafahah).

**العربية:** هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط
ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا
بالمشافهة.

## How this Space is built

The Space serves a static deployment of the app already committed in
[`obadx/quran-muaalem/web`](https://github.com/obadx/quran-muaalem/tree/main/web).
The source of truth stays in quran-muaalem; the Space files are synced from
that directory.

Static Spaces that require a build command need HF build credits, so this
Space uses a direct static upload instead. Use
`quran-muaalem/web/tools/sync_hf_space.py` to refresh it after app changes.
