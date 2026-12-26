<div align="center">

[English](README_EN.md) | **العربية**

</div>

---
# Quran Muaalem

<div align="center">
<strong>بعون الله وتوفيقه لا شريك له نقدم المعلم القرآني الذكي القادر على كشف أخطاء التلاوة والتجويد وصفات الحروف</strong>

[![PyPI][pypi-badge]][pypi-url]
[![Python Versions][python-badge]][python-url]
[![Hugging Face Model][hf-model-badge]][hf-model-url]
[![Hugging Face Dataset][hf-dataset-badge]][hf-dataset-url]
[![Google Colab][colab-badge]][colab-url]
[![arXiv][arxiv-badge]][arxiv-url]
[![QML License][qml-badge]][qml-url]
[![Discord][discord-badge]][discord-url]

</div>

[pypi-badge]: https://img.shields.io/pypi/v/quran-muaalem.svg
[pypi-url]: https://pypi.org/project/quran-muaalem/
[qml-badge]: https://img.shields.io/badge/License-QML%201.1-blue.svg
[qml-url]: https://github.com/obadx/quran-muaalem/blob/main/LICENSE
[python-badge]: https://img.shields.io/pypi/pyversions/quran-muaalem.svg
[python-url]: https://pypi.org/project/quran-muaalem/
[colab-badge]: https://img.shields.io/badge/Google%20Colab-Open%20in%20Colab-F9AB00?logo=google-colab&logoColor=white
[colab-url]: https://colab.research.google.com/drive/1If0G9NtdXiSRu6PVGtIMvLwxizF2jspn?usp=sharing
[hf-model-badge]: https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue
[hf-model-url]: https://huggingface.co/obadx/muaalem-model-v3_2
[hf-dataset-badge]: https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-orange
[hf-dataset-url]: https://huggingface.co/datasets/obadx/muaalem-annotated-v3
[arxiv-badge]: https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg
[arxiv-url]: https://arxiv.org/abs/2509.00094
[discord-badge]: https://img.shields.io/badge/Discord-Join%20Community-7289da?logo=discord&logoColor=white
[discord-url]: https://discord.gg/hJWW6fCH

<div align="center" style="background-color: #f0f8ff; border-left: 5px solid #4CAF50; padding: 15px; margin: 20px 0; border-radius: 5px;">
  <h3 style="color: #2c3e50; margin-top: 0;">📖 جرّب المعلم القرآني</h3>
  <p style="margin: 10px 0;">تطبيق LiteRT يعمل بالكامل على جهازك — لا يُرفع الصوت إلى أي خادم.</p>
  <a href="https://obadx.github.io/quran-muaalem/" style="display: inline-block; background-color: #4CAF50; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; font-weight: bold; margin: 10px 0;">افتح التطبيق على GitHub Pages</a>
  <a href="https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo" style="display: inline-block; background-color: #2563eb; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; font-weight: bold; margin: 10px 0;">جرّبه على Hugging Face Spaces</a>
  <a href="https://huggingface.co/obadx/muaalem-fastconformer-base-v1" style="display: inline-block; background-color: #0f766e; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; font-weight: bold; margin: 10px 0;">نموذج Hugging Face</a>
</div>

[![ALT_TEXT](https://img.youtube.com/vi/CsFoznO08-Q/0.jpg)](https://www.youtube.com/watch?v=CsFoznO08-Q)


## جدول المحتويات

- [إشعار الذكاء الاصطناعي](#إشعار-الذكاء-الاصطناعي)
- [المميزات](#المميزات)
- [المعمارية](#المعمارية)
- [الخطوات المختصرة للتطوير](#الخطوات-المختصرة-للتطوير)
- [استخدام النموذج](#استخدام-النموذج)
- [Basic Usage Example](#basic-usage-example)
- [خوادم API](#خوادم-api)
- [إعدادات المحرك (EngineSettings)](#إعدادات-المحرك-enginesettings)
- [إعدادات التطبيق (AppSettings)](#إعدادات-التطبيق-appsettings)
- [نقاط النهاية](#نقاط-النهاية)
- [خصائص المصحف (MoshafAttributes)](#خصائص-المصحف-moshafattributes)
- [قواعد التجويد (Tajweed Rules)](#قواعد-التجويد-tajweed-rules)
- [مثال: البحث في القرآن (Search Endpoint)](#مثال-البحث-في-القرآن-search-endpoint)
- [مثال كامل: تصحيح التلاوة](#مثال-كامل-تصحيح-التلاوة)
- [وثائق OpenAPI التفاعلية](#وثائق-openapi-التفاعلية)
- [التواصل](#التواصل)
- [الترخيص](#الترخيص)
- [الأسئلة الشائعة حول الترخيص](#الأسئلة-الشائعة-حول-الترخيص)
- [سجل التغييرات (Changelog)](https://github.com/obadx/quran-muaalem/blob/main/CHANGELOG.md)

## إشعار الذكاء الاصطناعي

> **العربية:** هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.
>
> **English:** This Quranic Teacher is an artificial-intelligence model that may make mistakes. It is intended for assistance only and must not be relied upon. It is not a replacement for a proficient, authorized teacher, because the Quran is only received through oral transmission (mushafahah).

النص العربي هو المرجع في حال اختلاف النسخ.

> ⚠️ **تنبيه الترقية إلى 0.4.0:** يعتمد هذا الإصدار على
> `quran-transcript>=0.7.1` ويغيّر شكل `errors` في `/correct-recitation` إلى
> `list[quran_transcript.ReciterError]` مباشرة. راجع
> [سجل التغييرات ودليل الترقية](https://github.com/obadx/quran-muaalem/blob/main/CHANGELOG.md)
> قبل تحديث العملاء. يدعم المشروع Python 3.10–3.15، ويُختبر 3.15 في CI.

## المميزات

* مدرب على الرسم الصوتي للقرآن الكريم: [quran-transcript](https://github.com/obadx/quran-transcript) القادر على كشف أخطاء الحروف والتجويد وصفات الحروف
* نموذج معقول الحجم 660 MP 
* يحتاج فقط إله 1.5 GB من ذاكرة معالج الرسوميات
* معمارية مبتكرة: CTC متعدد المستويات

## المعمارية
معمارية مبتكرة: CTC متعدد المستويات. حيث كل مستوي يتدرب على وجه معين

![multi-lvel-ctc](./assets/figures/mutli-level-ctc.png)

## الخطوات المختصرة للتطوير

* تجميع التلاوت القرآنية من القراء المتقنين: [prepare-quran-dataset](https://github.com/obadx/prepare-quran-dataset)
* تقسيم التلاوت على حسب الوقف وليس الآية باستخدام [المقسم](https://github.com/obadx/recitations-segmenter)
* الحصو على النص القرآني من المقاطع الصوتية باسخدام [نموذج ترتيل](https://huggingface.co/tarteel-ai/whisper-base-ar-quran)
* تصحيح النصوص المستخرجة من ترتيل باستخدام  [خوارزمية التسميع](https://github.com/obadx/quran-transcript)
* تحويل الرسم الإملائي للرسم العثماني: [quran-transcript](https://github.com/obadx/quran-transcript)
* تحويل الرسم العثماني للرسم الصوتي للقرآني الكريم الذي يصف كل قواعد التجويد ما عدا الإشمام: [quran-transcript](https://github.com/obadx/quran-transcript)
* تدريب النموذج على معمارية [Wav2Vec2BERT](https://huggingface.co/docs/transformers/model_doc/wav2vec2-bert)


## استخدام النموذج


### استخدام النموذج عن طريق واجهة gradio

قم بتزيل  [uv](https://docs.astral.sh/uv/) 

```bash
pip install uv
```
أو
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

بعد ذلك قم بتنزيل `ffmpeg`

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

أو من خلال `anaconda`
```bash
conda install ffmpeg
```

قم بتشغيل `gradio` ب command واحد فقط:
```bash
uvx --no-cache --from https://github.com/obadx/quran-muaalem.git[ui]  quran-muaalem-ui
```
او
```bash
uvx quran-muaalem[ui]  quran-muaalem-ui
```

### عن طريق python API


#### Installation

First, install the required dependencies:

```bash
# Install system dependencies
sudo apt-get install -y ffmpeg libsndfile1 portaudio19-dev

# Install Python packages
pip install quran-muaalem librosa "numba>=0.61.2"
```

يتطلب المشروع Python 3.10 أو أحدث، ويُختبر في CI على Python 3.10–3.15.

## Basic Usage Example

```python
"""
Basic example of using the Quran Muaalem package for phonetic analysis of Quranic recitation.
"""

from dataclasses import asdict
import json
import logging

from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
import torch
from librosa.core import load

# Import the main Muaalem class (adjust import based on your actual package structure)
from quran_muaalem import Muaalem
from quran_muaalem.explain import  explain_for_terminal
# Setup logging to see informative messages
logging.basicConfig(level=logging.INFO)

def analyze_recitation(audio_path):
    """
    Analyze a Quranic recitation audio file using the Muaalem model.
    
    Args:
        audio_path (str): Path to the audio file to analyze
    """
    # Configuration
    sampling_rate = 16000  # Must be 16000 Hz
    device = "cuda" if torch.cuda.is_available() else "cpu"  # Use GPU if available
    
    # Step 1: Prepare the Quranic reference text
    # Get the Uthmani script for a specific verse (Aya 8, Surah 75 in this example)
    uthmani_ref = Aya(8, 75).get_by_imlaey_words(17, 9).uthmani
    
    # Step 2: Configure the recitation style (Moshaf attributes)
    moshaf = MoshafAttributes(
        rewaya="hafs",        # Recitation style (Hafs is most common)
        madd_monfasel_len=2,  # Length of separated elongation
        madd_mottasel_len=4,  # Length of connected elongation
        madd_mottasel_waqf=4, # Length of connected elongation when stopping
        madd_aared_len=2,     # Length of necessary elongation
    )
    # see: https://github.com/obadx/prepare-quran-dataset?tab=readme-ov-file#moshaf-attributes-docs
    
    # Step 3: Convert text to phonetic representation
    # see docs for phnetizer: https://github.com/obadx/quran-transcript
    phonetizer_out = quran_phonetizer(uthmani_ref, moshaf, remove_spaces=True)
    
    # Step 4: Initialize the Muaalem model
    muaalem = Muaalem(device=device)
    
    # Step 5: Load and prepare the audio
    wave, _ = load(audio_path, sr=sampling_rate, mono=True)
    
    # Step 6: Process the audio with the model
    # The model analyzes the phonetic properties of the recitation
    outs = muaalem(
        [wave],           # Audio data
        [phonetizer_out],          # Phonetic reference
        sampling_rate=sampling_rate
    )
    
    # Step 7: Display the results
    for out in outs:
        print("Predicted Phonemes:", out.phonemes.text)
        
        # Display detailed phonetic features for each phoneme
        for sifa in out.sifat:
            print(json.dumps(asdict(sifa), indent=2, ensure_ascii=False))
            print("*" * 30)
        print("-" * 40)

    # Explaining Results
    explain_for_terminal(
        outs[0].phonemes.text,
        phonetizer_out.phonemes,
        outs[0].sifat,
        phonetizer_out.sifat,
    )


if __name__ == "__main__":
    # Replace with the path to your audio file
    audio_path = "./assets/test.wav"
    
    try:
        analyze_recitation(audio_path)
    except Exception as e:
        logging.error(f"Error processing audio: {e}")
```

Output:

```bash
ءِننننَللَااهَبِكُللِشَيءِنعَلِۦۦمُ۾۾۾بَرَااااءَتُممممِنَللَااهِوَرَسُۥۥلِه
```

| Phonemes | Tafashie | Qalqla | Ghonna | Hams Or Jahr | Safeer | Tikraar | Tafkheem Or Taqeeq | Istitala | Shidda Or Rakhawa | Itbaq |
|:--------:|:--------:|:------:|:------:|:------------:|:------:|:-------:|:-----------------:|:--------:|:-----------------:|:-----:|
| ءِ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| ننننَ | not_motafashie | not_moqalqal | maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| للَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | mofakham | not_mostateel | between | monfateh |
| اا | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | mofakham | not_mostateel | rikhw | monfateh |
| هَ | not_motafashie | not_moqalqal | not_maghnoon | hams | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| بِ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| كُ | not_motafashie | not_moqalqal | not_maghnoon | hams | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| للِ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| شَ | motafashie | not_moqalqal | not_maghnoon | hams | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| ي | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| ءِ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| ن | not_motafashie | not_moqalqal | maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| عَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| لِ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| ۦۦ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| مُ | not_motafashie | not_moqalqal | maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| ۾۾۾ | not_motafashie | not_moqalqal | maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| بَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| رَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | mokarar | mofakham | not_mostateel | between | monfateh |
| اااا | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | mofakham | not_mostateel | rikhw | monfateh |
| ءَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| تُ | not_motafashie | not_moqalqal | not_maghnoon | hams | no_safeer | not_mokarar | moraqaq | not_mostateel | shadeed | monfateh |
| ممممِ | not_motafashie | not_moqalqal | maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| نَ | not_motafashie | not_moqalqal | maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| للَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | mofakham | not_mostateel | between | monfateh |
| اا | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | mofakham | not_mostateel | rikhw | monfateh |
| هِ | not_motafashie | not_moqalqal | not_maghnoon | hams | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| وَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| رَ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | mokarar | mofakham | not_mostateel | between | monfateh |
| سُ | not_motafashie | not_moqalqal | not_maghnoon | hams | safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| ۥۥ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |
| لِ | not_motafashie | not_moqalqal | not_maghnoon | jahr | no_safeer | not_mokarar | moraqaq | not_mostateel | between | monfateh |
| ه | not_motafashie | not_moqalqal | not_maghnoon | hams | no_safeer | not_mokarar | moraqaq | not_mostateel | rikhw | monfateh |



### API Docs

```python
class Muaalem:
    def __init__(
        self,
        model_name_or_path: str = "obadx/muaalem-model-v3_2",
        device: str = "cpu",
        dtype=torch.bfloat16,
    ):
        """
        Initializing Muallem Model

        Args:
            model_name_or_path: the huggingface model name or path
            device: the device to run model on
            dtype: the torch dtype. Default is `torch.bfloat16` as the model was trained on
        """

    @torch.no_grad()
    def __call__(
        self,
        waves: list[list[float] | torch.FloatTensor | NDArray],
        ref_quran_phonetic_script_list: list[QuranPhoneticScriptOutput],
        sampling_rate: int,
    ) -> list[MuaalemOutput]:
        """Infrence Funcion for the Quran Muaalem Project

                waves: input waves  batch , seq_len with different formats described above
                ref_quran_phonetic_script_list (list[QuranPhoneticScriptOutput]): list of the
                    phonetized ouput of `quran_transcript.quran_phonetizer` with `remove_space=True`

                sampleing_rate (int): has to be 16000

        Returns:
            list[MuaalemOutput]:
                A list of output objects, each containing phoneme predictions and their
                phonetic features (sifat) for a processed input.

            Each MuaalemOutput contains:
                phonemes (Unit):
                    A dataclass representing the predicted phoneme sequence with:
                        text (str): Concatenated string of all phonemes.
                        probs (Union[torch.FloatTensor, list[float]]):
                            Confidence probabilities for each predicted phoneme.
                        ids (Union[torch.LongTensor, list[int]]):
                            Token IDs corresponding to each phoneme.

                sifat (list[Sifa]):
                    A list of phonetic feature dataclasses (one per phoneme) with the
                    following optional properties (each is a SingleUnit or None):
                        - phonemes_group (str): the phonemes associated with the `sifa`
                        - hams_or_jahr (SingleUnit): either `hams` or `jahr`
                        - shidda_or_rakhawa (SingleUnit): either `shadeed`, `between`, or `rikhw`
                        - tafkheem_or_taqeeq (SingleUnit): either `mofakham`, `moraqaq`, or `low_mofakham`
                        - itbaq (SingleUnit): either `monfateh`, or `motbaq`
                        - safeer (SingleUnit): either `safeer`, or `no_safeer`
                        - qalqla (SingleUnit): eithr `moqalqal`, or `not_moqalqal`
                        - tikraar (SingleUnit): either `mokarar` or `not_mokarar`
                        - tafashie (SingleUnit): either `motafashie`, or `not_motafashie`
                        - istitala (SingleUnit): either `mostateel`, or `not_mostateel`
                        - ghonna (SingleUnit): either `maghnoon`, or `not_maghnoon`

            Each SingleUnit in Sifa properties contains:
                text (str): The feature's categorical label (e.g., "hams", "shidda").
                prob (float): Confidence probability for this feature.
                idx (int): Identifier for the feature class.
        """
```


---

## خوادم API

يحتوي المحرك على ميزتين أساسيتين :
1. البحث بالصوت في القرآن الكريم
2. تصحيح التلاوات القرآنية بقواعد التجويد

يتكون ال API من:

1. **المحرك (Engine)**: يشغّل نموذج Wav2Vec2-BERT لتحويل الصوت إلى فونيمات
2. **التطبيق (App)**: يوفر واجهات البحث والتصحيح والنسخ

### التثبيت

```bash
uv add quran-muaalem[engine]
```

### تشغيل الخوادم

```bash
# الطرفية الأولى: تشغيل المحرك (منفذ 8000)
uv run quran-muaalem-engine

# الطرفية الثانية: تشغيل التطبيق (منفذ 8001)
uv run quran-muaalem-app
```

---

## إعدادات المحرك (EngineSettings)

الإعدادات موجودة في `src/quran_muaalem/engine/settings.py`:

| الإعداد | النوع | القيمة الافتراضية | الوصف |
|---------|-------|-------------------|-------|
| `model_name_or_path` | string | `obadx/muaalem-model-v3_2` | مسار نموذج HuggingFace |
| `dtype` | string | `bfloat16` | نوع البيانات: `float32`, `float16`, `bfloat16` |
| `max_audio_seconds` | float | `15` | الحد الأقصى لطول الصوت بالثواني |
| `max_batch_size` | int | `128` | حجم الدفعة القصوى للمعالجة |
| `batch_timeout` | float | `0.4` | مهلة الانتظار للدفعة بالثواني |
| `host` | string | `0.0.0.0` | عنوان ربط الخادم |
| `port` | int | `8000` | منفذ الخادم |
| `accelerator` | string | `cuda` | معالج الأجهزة: `cuda`, `cpu`, `mps` |
| `devices` | int | `1` | عدد الأجهزة |
| `workers_per_device` | int | `1` | عدد العمال لكل جهاز |
| `timeout` | float | `90.0` | مهلة الطلب بالثواني |

عند استخدام `accelerator=cpu` يتم تحميل النموذج تلقائيًا بدقة `float32`. ويستخدم
المحرك `ffmpeg` كخيار احتياطي لقراءة صيغ الهواتف مثل M4A/AAC/AMR.

---

## إعدادات التطبيق (AppSettings)

الإعدادات موجودة في `src/quran_muaalem/app/settings.py`:

| الإعداد | القيمة الافتراضية | الوصف |
|---------|-------------------|-------|
| `engine_url` | `http://0.0.0.0:8000/predict` | رابط نقطة `/predict` في المحرك |
| `host` | `0.0.0.0` | عنوان ربط الخادم |
| `port` | `8001` | منفذ الخادم |
| `error_ratio` | `0.1` | نسبة الخطأ المسموحة للبحث (0.0-1.0) |
| `max_workers_phonetic_search` | `cpu_count // 2` | عدد عمليات البحث الصوتية المتزامنة |
| `max_workers_phonetization` | `cpu_count // 2` | عدد عمليات الفونتة المتزامنة |

---

## نقاط النهاية

### المحرك (Engine) - المنفذ 8000

| النقطة | الوصف |
|--------|-------|
| `/predict` | تحويل الصوت إلى فونيمات |
| `/health` | فحص حالة الخادم |
| `/docs` | وثائق OpenAPI التفاعلية |
| `/redoc` | وثائق ReDoc البديلة |

### التطبيق (App) - المنفذ 8001

| النقطة | الوصف |
|--------|-------|
| `/health` | فحص حالة التطبيق والاتصال بالمحرك |
| `/search` | البحث في القرآن بالصوت أو النص الصوتي |
| `/correct-recitation` | تحليل التلاوة واكتشاف أخطاء التجويد |
| `/transcript` | نسخ الصوت إلى نص صوتي (وكيل للمحرك) |
| `/docs` | وثائق OpenAPI التفاعلية |
| `/redoc` | وثائق ReDoc البديلة |

---

## خصائص المصحف (MoshafAttributes)

هذه الخصائص تُعرّف قواعد التلاوة لقراءة حفص. جميع الحقول اختيارية:

| الخاصية | العربية | القيم | القيمة الافتراضية | الوصف |
|---------|---------|-------|-------------------|-------|
| `rewaya` | الرواية | `hafs` (حفص) | `hafs` | نوع قراءة القرآن |
| `recitation_speed` | سرعة التلاوة | `mujawad` (مجود), `above_murattal` (فويق المرتل), `murattal` (مرتل), `hadr` (حدر) | `murattal` | سرعة التلاوة مرتبة من الأبطأ إلى الأسرع |
| `takbeer` | التكبير | `no_takbeer` (لا تكبير), `beginning_of_sharh` (التكبير من أول الشرح لأول الناس), `end_of_doha` (التكبير من آخر الضحى لآخر الناس), `general_takbeer` (التكبير أول كل سورة إلا التوبة) | `no_takbeer` | طرق إضافة التكبير (الله أكبر) بعد الاستعاذة (استعاذة) وبين نهاية السورة وبداية السورة |
| `madd_monfasel_len` | مد المنفصل | `2`, `3`, `4`, `5` | `4` | مقدار مد المنفصل (مد النفصل) لقراءة حفص |
| `madd_mottasel_len` | مقدار المد المتصل | `4`, `5`, `6` | `4` | مقدار المد المتصل لقراءة حفص |
| `madd_mottasel_waqf` | مقدار المد المتصل وقفا | `4`, `5`, `6` | `4` | مقدار المد المتصل عند الوقف لقراءة حفص |
| `madd_aared_len` | مقدار مد العارض | `2`, `4`, `6` | `4` | مقدار مد العارض للسكون |
| `madd_alleen_len` | مقدار مد اللين | `2`, `4`, `6` | `None` | مقدار مد اللين عند الوقف (يختصر إلى madd_aared_len) |
| `ghonna_lam_and_raa` | غنة اللام و الراء | `ghonna` (غنة), `no_ghonna` (لا غنة) | `no_ghonna` | الغنة في إدغام النون مع اللام والراء لقراءة حفص |
| `meem_aal_imran` | ميم آل عمران | `waqf` (وقف), `wasl_2` (فتح الميم ومدها حركتين), `wasl_6` (فتح الميم ومدها ستة حركات) | `waqf` | طريقة قراءة {الم الله} في حالة الوصل |
| `madd_yaa_alayn_alharfy` | مقدار المد اللازم الحرفي للعين | `2`, `4`, `6` | `6` | مقدار المد الحرفي اللازم لحرف العين في سورة مريم والشورى |
| `saken_before_hamz` | الساكن قبل الهمز | `tahqeek` (تحقيق), `general_sakt` (سكت عام), `local_sakt` (سكت خاص) | `tahqeek` | كيفية قراءة الساكن قبل الهمز لقراءة حفص |
| `sakt_iwaja` | السكت عند عوجا في الكهف | `sakt` (سكت), `waqf` (وقف), `idraj` (إدراج) | `waqf` | كيفية قراءة عوجا (Iwaja) في سورة الكهف |
| `sakt_marqdena` | السكت عند مرقدنا في يس | `sakt` (سكت), `waqf` (وقف), `idraj` (إدراج) | `waqf` | كيفية قراءة مرقدنا (Marqadena) في سورة يس |
| `sakt_man_raq` | السكت عند من راق في القيامة | `sakt` (سكت), `waqf` (وقف), `idraj` (إدراج) | `sakt` | كيفية قراءة من راق (Man Raq) في سورة القيامة |
| `sakt_bal_ran` | السكت عند بل ران في المطففين | `sakt` (سكت), `waqf` (وقف), `idraj` (إدراج) | `sakt` | كيفية قراءة بل ران (Bal Ran) في سورة المطففين |
| `sakt_maleeyah` | وجه قوله {ماليه هلك} بالحاقة | `sakt` (سكت), `waqf` (وقف), `idgham` (إدغام) | `waqf` | كيفية قراءة ماليه هلك في سورة الحاقة |
| `between_anfal_and_tawba` | وجه بين الأنفال والتوبة | `waqf` (وقف), `sakt` (سكت), `wasl` (وصل) | `waqf` | كيفية قراءة نهاية سورة الأنفال وبداية سورة التوبة |
| `noon_and_yaseen` | الإظهار في النون | `izhar` (إظهار), `idgham` (إدغام) | `izhar` | إدغام النون في يس ون والقلم |
| `yaa_ataan` | إثبات الياء وحذفها وقفا | `wasl` (وصل), `hadhf` (حذف), `ithbat` (إثبات) | `wasl` | إثبات أو حذف الياء في {آتاني} في سورة النمل |
| `start_with_ism` | وجه البدأ بكلمة {الاسم} | `wasl` (وصل), `lism` (لسم), `alism` (ألسم) | `wasl` | حكم البدأ بكلمة الاسم في سورة الحجرات |
| `yabsut` | السين والصاد في {يقبض ويبسط} | `seen` (سين), `saad` (صاد) | `seen` | النطق في سورة البقرة |
| `bastah` | السين والصاد في {بسطة} | `seen` (سين), `saad` (صاد) | `seen` | النطق في سورة الأعراف |
| `almusaytirun` | السين والصاد في {المصيطرون} | `seen` (سين), `saad` (صاد) | `saad` | النطق في سورة الطور |
| `bimusaytir` | السين والصاد في {بمصيطر} | `seen` (سين), `saad` (صاد) | `saad` | النطق في سورة الغاشية |
| `tasheel_or_madd` | همزة الوصل | `tasheel` (تسهيل), `madd` (مد) | `madd` | تسهيل أو مد همزة الوصل في {آلذكرين} |
| `yalhath_dhalik` | الإدغام في {يلهث ذلك} | `izhar` (إظهار), `idgham` (إدغام), `waqf` (وقف) | `idgham` | الإدغام في سورة الأعراف |
| `irkab_maana` | الإدغام في {اركب معنا} | `izhar` (إظهار), `idgham` (إدغام), `waqf` (وقف) | `idgham` | الإدغام في سورة هود |
| `noon_tamnna` | الإشمام والروم في {تأمنا} | `ishmam` (إشمام), `rawm` (روم) | `ishmam` | الإشمام والروم في سورة يوسف |
| `harakat_daaf` | حركة الضاد في {ضعف} | `fath` (فتح), `dam` (ضم) | `fath` | حركة الضاد في سورة الروم |
| `alif_salasila` | الألف في {سلاسلا} | `hadhf` (حذف), `ithbat` (إثبات), `wasl` (وصل) | `wasl` | إثبات أو حذف الألف في سورة الإنسان |
| `idgham_nakhluqkum` | إدغام القاف في الكاف | `idgham_kamil` (إدغام كامل), `idgham_naqis` (إدغام ناقص) | `idgham_kamil` | إدغام القاف في الكاف في سورة المرسلات |
| `raa_firq` | راء {فرق} في الشعراء | `waqf` (وقف), `tafkheem` (تفخيم), `tarqeeq` (ترقيق) | `tafkheem` | تفخيم وترقيق الراء في سورة الشعراء |
| `raa_alqitr` | راء {القطر} في سبأ | `wasl` (وصل), `tafkheem` (تفخيم), `tarqeeq` (ترقيق) | `wasl` | تفخيم وترقيق الراء في سورة سبأ |
| `raa_misr` | راء {مصر} في يونس | `wasl` (وصل), `tafkheem` (تفخيم), `tarqeeq` (ترقيق) | `wasl` | تفخيم وترقيق الراء في سورة يونس |
| `raa_nudhur` | راء {نذر} في القمر | `wasl` (وصل), `tafkheem` (تفخيم), `tarqeeq` (ترقيق) | `tafkheem` | تفخيم وترقيق الراء في سورة القمر |
| `raa_yasr` | راء {يسر} بالفجر | `wasl` (وصل), `tafkheem` (تفخيم), `tarqeeq` (ترقيق) | `tarqeeq` | تفخيم وترقيق الراء في سورة الفجر |
| `meem_mokhfah` | هل الميم مخفاة أو مدغمة | `meem` (ميم), `ikhfaa` (إخفاء) | `ikhfaa` | إخفاء أو إدغام الميم في حالة الإخفاء |

---

## قواعد التجويد (Tajweed Rules)

حقل `rule_type` داخل `ExplainedTajweedRule` هو `TajweedRuleType` (IntEnum) من
`quran_transcript.phonetics.tajweed_rulses`، ويُسلسل كعدد صحيح.

تشمل القيم الحالية:

| المجموعة | القيم |
|----------|-------|
| المدود | `NORMAL_MADD` (1), `LAZIM_MADD` (2), `ELEWAD_MADD` (3), `MONFASEL_MADD` (4), `MOTTASEL_MADD` (5), `LEEN_MADD` (6), `AARED_MADD` (7) |
| النون والميم الساكنتان | `IZHAR_NOON` (13), `IDGHAM_GONNAH_NOON` (14), `IQLAB_NOON` (15), `IKHFAA_NOON` (16), `IZHAR_MEEM` (17), `IDGHAM_MEEM` (18), `IKHFAA_MEEM` (19), `MOSHADAD_NOON` (20), `MOSHADAD_MEEM` (21) |
| قواعد أخرى | `IDGHAM_KAMEL` (22), `IZHAR` (23), `TASHDEED` (24), `TASHEEL` (27), `QALQALAH` (28), وقواعد همزة الوصل والتقاء الساكنين |

> للقائمة الكاملة والقيم العددية راجع `TajweedRuleType` في حزمة
> `quran-transcript`.

---

## مثال: البحث في القرآن (Search Endpoint)

البحث في القرآن باستخدام الصوت أو النص الصوتي.

### الأمر (curl)

```bash
curl -X 'POST' \
  'http://localhost:8001/search?error_ratio=0.1' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@WhatsApp Ptt 2026-02-20 at 1.56.35 PM.ogg;type=application/ogg'
```

### الاستجابة (JSON)

```json
{
  "phonemes": "ءَلِفلَااممِۦۦم",
  "results": [
    {
      "start": {
        "sura_idx": 2,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 2,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓ"
    },
    {
      "start": {
        "sura_idx": 3,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 3,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓ"
    },
    {
      "start": {
        "sura_idx": 7,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 7,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓصٓ"
    },
    {
      "start": {
        "sura_idx": 13,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 13,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓر"
    },
    {
      "start": {
        "sura_idx": 29,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 29,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓ"
    },
    {
      "start": {
        "sura_idx": 30,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 30,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓ"
    },
    {
      "start": {
        "sura_idx": 31,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 31,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓ"
    },
    {
      "start": {
        "sura_idx": 32,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 0,
        "phonemes_idx": 0
      },
      "end": {
        "sura_idx": 32,
        "aya_idx": 1,
        "uthmani_word_idx": 0,
        "uthmani_char_idx": 5,
        "phonemes_idx": 25
      },
      "uthmani_text": "الٓمٓ"
    }
  ],
  "message": null
}
```

### شرح الاستجابة

- **phonemes**: الفونيمات المستخرجة من الصوت المدخل
- **results**: قائمة النتائج المطابقة في القرآن الكريم، كل نتيجة تحتوي على:
  - **start**: موقع بداية المطابقة (رقم السورة، رقم الآية، موقع الكلمة، موقع الحرف، موقع الفونيم)
  - **end**: موقع نهاية المطابقة
  - **uthmani_text**: النص العثماني المطابق
- **message**: رسالة اختيارية (مثلاً إذا لم توجد نتائج)

### البحث بالنص الصوتي مباشرة

يمكنك أيضاً البحث مباشرة بالنص الصوتي بدون ملف صوتي:

```bash
curl -X 'POST' \
  'http://localhost:8001/search?phonetic_text=bismi&error_ratio=0.1'
```

---

## مثال كامل: تصحيح التلاوة

> ⚠️ **تحديث شكل الاستجابة — الإصدار 0.4.0**
>
> تغيّر شكل حقل `errors` في استجابة `/correct-recitation` في الإصدار 0.4.0:
>
> - `correctness_type` → `correctness`
> - `expected_len` / `predicted_len` أعداد صحيحة، و`-1` تعني عدم الانطباق
> - حقول جديدة: `expected_tashkeel` و`predicted_tashkeel`
> - قوائم قواعد التجويد تُعاد `[]` بدل `null`
> - كل قاعدة تحتوي `description`, `rule_type`, `ph_pivot`, `ph_deps`,
>   `uth_pivot`, `uth_deps`, `tag`, `golden_len`
>
> يرجى تحديث العملاء ليتوافقوا مع الشكل الجديد. راجع
> [سجل التغييرات](https://github.com/obadx/quran-muaalem/blob/main/CHANGELOG.md).

> 🖼️ **مثال على تفسير أخطاء التلاوة من quran-transcript:**
> [افتح تقرير HTML التفاعلي](https://1i9icqnx3k95w1nzrftq34kcjnx89rda.pastehtml.dev/)
>
> يعرض التقرير مواضع الأخطاء، وقواعد التجويد المرجعية، وسلوك تظليلها.

### الأمر (curl)

```bash
curl -X 'POST' \
  'http://localhost:8001/correct-recitation' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'error_ratio=0.1' \
  -F 'file=@WhatsApp Ptt 2026-02-20 at 1.56.35 PM.ogg;type=application/ogg'
```

### الاستجابة (JSON)

```json
{
  "start": {
    "sura_idx": 2,
    "aya_idx": 1,
    "uthmani_word_idx": 0,
    "uthmani_char_idx": 0,
    "phonemes_idx": 0
  },
  "end": {
    "sura_idx": 2,
    "aya_idx": 1,
    "uthmani_word_idx": 0,
    "uthmani_char_idx": 5,
    "phonemes_idx": 25
  },
  "predicted_phonemes": "ءَلِفلَااممِۦۦم",
  "reference_phonemes": "ءَلِفلَااااااممممِۦۦۦۦۦۦم",
  "uthmani_text": "الٓمٓ",
  "errors": [
    {
      "uthmani_pos": [1, 2],
      "ph_pos": [7, 13],
      "error_type": "tajweed",
      "speech_error_type": "replace",
      "expected_ph": "اااااا",
      "preditected_ph": "اا",
      "expected_len": 6,
      "predicted_len": 2,
      "expected_tashkeel": null,
      "predicted_tashkeel": null,
      "ref_tajweed_rules": [
        {
          "name": {"ar": "المد اللازم", "en": "Lazem Madd"},
          "description": {"ar": "", "en": ""},
          "rule_type": 2,
          "correctness": "count",
          "ph_pivot": [7, 13],
          "ph_deps": [[13, 17]],
          "tag": "",
          "uth_pivot": [1, 2],
          "uth_deps": [[2, 4]],
          "golden_len": 6
        }
      ],
      "inserted_tajweed_rules": [],
      "replaced_tajweed_rules": [],
      "missing_tajweed_rules": []
    },
    {
      "uthmani_pos": [3, 4],
      "ph_pos": [13, 18],
      "error_type": "tajweed",
      "speech_error_type": "replace",
      "expected_ph": "ممممِ",
      "preditected_ph": "ممِ",
      "expected_len": 2,
      "predicted_len": 1.0,
      "expected_tashkeel": null,
      "predicted_tashkeel": null,
      "ref_tajweed_rules": [
        {
          "name": {"ar": "إدغام الميم الساكنة", "en": "Idgham for Sakin Meem"},
          "description": {"ar": "", "en": ""},
          "rule_type": 18,
          "correctness": "count",
          "ph_pivot": [13, 17],
          "ph_deps": [[13, 13]],
          "tag": "",
          "uth_pivot": [2, 4],
          "uth_deps": [[1, 2]],
          "golden_len": 2
        }
      ],
      "inserted_tajweed_rules": [],
      "replaced_tajweed_rules": [],
      "missing_tajweed_rules": []
    },
    {
      "uthmani_pos": [3, 4],
      "ph_pos": [18, 24],
      "error_type": "tajweed",
      "speech_error_type": "replace",
      "expected_ph": "ۦۦۦۦۦۦ",
      "preditected_ph": "ۦۦ",
      "expected_len": 6,
      "predicted_len": 2,
      "expected_tashkeel": null,
      "predicted_tashkeel": null,
      "ref_tajweed_rules": [
        {
          "name": {"ar": "المد اللازم", "en": "Lazem Madd"},
          "description": {"ar": "", "en": ""},
          "rule_type": 2,
          "correctness": "count",
          "ph_pivot": [18, 24],
          "ph_deps": [[24, 25]],
          "tag": "",
          "uth_pivot": [3, 4],
          "uth_deps": [[3, 4]],
          "golden_len": 6
        }
      ],
      "inserted_tajweed_rules": [],
      "replaced_tajweed_rules": [],
      "missing_tajweed_rules": []
    }
  ]
}
```

### شرح الاستجابة

- **start/end**: موقع النتيجة في القرآن (رقم السورة، رقم الآية، موقع الكلمة، موقع الحرف، موقع الفونيم)
- **predicted_phonemes**: الفونيمات المتوقعة من الصوت
- **reference_phonemes**: الفونيمات المرجعية من النص القرآني باستخدام خصائص المصحف
- **uthmani_text**: النص العثماني المطابق
- **errors**: قائمة `quran_transcript.ReciterError` مباشرة من `explain_error`، وكل خطأ يحتوي على:
  - **error_type**: نوع الخطأ (`tajweed` = تجويد، `normal` = عادي، `tashkeel` = تشكيل)
  - **speech_error_type**: نوع خطأ الكلام (`insert` = إدخال، `delete` = حذف، `replace` = استبدال)
  - **expected_ph / preditected_ph**: الفونيم المتوقع والمتنبأ به (الاسم `preditected_ph` مأخوذ كما هو من المكتبة)
  - **expected_len / predicted_len**: أعداد صحيحة؛ القيمة `-1` تعني عدم الانطباق. قد ترجع المكتبة قيمة عشرية مثل `1.0` في بعض الحالات
  - **expected_tashkeel / predicted_tashkeel**: الحركة المتوقعة والمسموعة (`fatha`, `dama`, `kasra`, `skoon` أو `null`)
  - **ref_tajweed_rules / inserted_tajweed_rules / replaced_tajweed_rules / missing_tajweed_rules**: قوائم قواعد التجويد، وقد تكون فارغة `[]`
  - كل قاعدة تحتوي على **name**, **description**, **rule_type** (عدد صحيح من `TajweedRuleType`), **correctness** (`match`, `count`, `descriptive`), **ph_pivot**, **ph_deps**, **tag**, **uth_pivot**, **uth_deps**, **golden_len**

---

## وثائق OpenAPI التفاعلية

للحصول على وثائق تفاعلية كاملة مع أمثلة وأوصاف مفصلة لكل المعلمة، الرجاء زيارة:

- **التطبيق (App)**: http://localhost:8001/docs
- **المحرك (Engine)**: http://localhost:8000/docs

تحتوي هذه الوثائق على:
- جميع نقاط النهاية مع أوصافها الكاملة
- جميع المعاملات مع قيمها الافتراضية ونوع البيانات
- أمثلة تفاعلية لكل نقطة نهاية
- مخططات الاستجابة الكاملة
- إمكانية التنفيذ المباشر من المتصفح

---

## التواصل

للاستفسارات والاقتراحات والدعم، يمكنكم التواصل معنا عبر البريد الإلكتروني:

[quran.muaalem@gmail.com](mailto:quran.muaalem@gmail.com)

---

## الترخيص

هذا المشروع مرخّص بموجب **Quran Muaalem License (QML)، الإصدار 1.1** — رخصة Apache 2.0 مع شروط إضافية. راجع [LICENSE](https://github.com/obadx/quran-muaalem/blob/main/LICENSE) للنص الكامل. معرّف SPDX: `LicenseRef-QML-1.1`.

### الشروط الإضافية

1. **استخدام الذكاء الاصطناعي والإفصاح عنه.** يستخدم العمل نموذج ذكاء اصطناعي قد يخطئ، وهو للإعانة فقط ولا يجوز الاعتماد عليه أو تقديمه بديلاً عن معلّم متقن ومجاز. ويجب عرض إشعار الذكاء الاصطناعي قبل الاستخدام الأول وإتاحته دائمًا.
2. **الالتزام بأحكام الشريعة الإسلامية.** يجب أن يلتزم كل استخدام وتعديل وتوزيع ونشر بأحكام الشريعة الإسلامية، وأي استخدام لا يلتزم بذلك غير مرخّص.
3. **حظر الإعلانات.** لا يجوز أن يتضمن العمل أو أي منتج مشمول إعلانات أو شيفرة تقديم إعلانات أو تتبّعًا إعلانيًا أو بيع/مشاركة بيانات المستخدمين لأغراض إعلانية. ويبقى التحليلات العامة وتقارير الأعطال مسموحًا بها.
4. **الاستخدام التجاري والوصول المجاني.** يُسمح بالاستخدام التجاري. وإذا فرضت أي رسوم على الوصول إلى العمل أو أي منتج مشمول، فيجب عرض خيار **«لا أستطيع الدفع»** بشكل ظاهر قبل طلب الدفع. ويجب أن يمنح وصولًا مجانيًا إلى كل ميزة تتأثر بالنموذج: فورًا وبدون مراجعة بشرية للمستخدمين في الاقتصادات منخفضة الدخل والشريحة الدنيا من الدخل المتوسط حسب تصنيف البنك الدولي، وخلال 24 ساعة كحد أقصى من الطلب لجميع المستخدمين الآخرين. لا يجوز طلب أي بيانات دفع لطلب الوصول المجاني أو الحصول عليه، ولا يجوز طلب أي دفعة أثناء انتظار الطلب.
5. **الإخلال وفترة التصحيح.** إذا خالفت هذا الترخيص ولم تصحّح الإخلال خلال ثلاثين (30) يومًا من أيهما أسبق: الإشعار الكتابي من المرخّص أو أي مساهم، أو وقت علمك بالإخلال، فإن جميع التراخيص الممنوحة لك بموجب هذا الترخيص تنتهي تلقائيًا. وإذا صحّحت الإخلال خلال تلك المدة، تبقى تراخيصك سارية.

---

## الأسئلة الشائعة حول الترخيص

> هذه الأسئلة الشائعة تلخّص **QML 1.1** بلغة مبسّطة، وليست بديلاً عن ملف [LICENSE](https://github.com/obadx/quran-muaalem/blob/main/LICENSE). عند أي اختلاف يكون الترخيص هو المرجع. وتبقى النسخ الموزّعة بموجب QML 1.0 خاضعة لـ QML 1.0.

### هل يمكنني استخدام هذا النموذج تجاريًا؟

نعم، يُسمح بالاستخدام التجاري. وإذا فرضت رسومًا على المستخدمين مقابل الوصول، فيجب عرض خيار **«لا أستطيع الدفع»** بشكل ظاهر داخل الواجهة قبل طلب أي دفع. وعند اختياره يجب أن يمنح وصولًا مجانيًا إلى كل ميزة تتأثر بالنموذج:

- **فورًا وبدون مراجعة بشرية** للمستخدمين في الاقتصادات منخفضة الدخل والشريحة الدنيا من الدخل المتوسط حسب تصنيف البنك الدولي، ويُحدَّد الموقع بوسائل معقولة تجاريًا (مثل عنوان IP أو منطقة متجر التطبيقات أو إعدادات الجهاز)؛
- **خلال 24 ساعة من الطلب** لجميع المستخدمين الآخرين.

لا يجوز طلب أي بيانات دفع لطلب الوصول المجاني أو الحصول عليه، ولا يجوز طلب أي دفعة أثناء انتظار الطلب. وإذا تعذّر تحديد الموقع، فيجب توفير مسار الـ 24 ساعة. ولا يُسمح بالإعلانات مطلقًا.

### هل إصدار Muaalem v3.2 مرخّص بموجب QML؟

نعم. تُوزَّع النسخ الجديدة من `muaalem-model-v3_2` بموجب **QML 1.1**. أما النسخ التي تم الحصول عليها مسبقًا بموجب QML 1.0 فتحتفظ بالحقوق الممنوحة بموجب QML 1.0. وتظل النماذج المُحسَّنة بالتدريب الإضافي أو المُكمَّمة أو المدمجة أو المُحوَّلة مشتقاتٍ للنموذج وخاضعة لـ QML.

### كم مرة يجب عرض إشعار الذكاء الاصطناعي؟

يجب عرض إشعار الذكاء الاصطناعي **قبل الاستخدام الأول**، وإبقاؤه متاحًا دائمًا من القائمة الرئيسية أو شاشة «حول» أو «مساعدة». ويجب أن يظهر بكل لغة تقدّمها الواجهة، مع تضمين العربية دائمًا، وأن يكون في بروز المعلومات القانونية أو معلومات «حول» الأخرى على الأقل، وبحجم لا يقل عن النص العادي. لا يشترط QML إشعارات دورية؛ ونوصي بإعادة عرض الإشعار دوريًا، مثلًا أسبوعيًا، لكن ذلك اختياري.

### هل يمكنني تعديل إشعار الذكاء الاصطناعي؟

لا يجوز تغيير معناه أو حذف أي جزء منه. يمكنك ترجمته، لكن يجب أن يحتفظ الإشعار بعناصره الأربعة المطلوبة: أنه نموذج ذكاء اصطناعي قد يخطئ؛ وأنه للإعانة فقط ولا يُعتمد عليه؛ وأنه ليس بديلاً عن معلّم متقن مجاز؛ وأن القرآن لا يُؤخذ إلا بالمشافهة. ويجب إظهاره دائمًا باللغة العربية إلى جانب لغة الواجهة. واستخدام الترجمات الرسمية كما هي هو الخيار الأبسط للامتثال. وإذا وجدت خطأً، فافتح Issue أو راسلنا على [quran.muaalem@gmail.com](mailto:quran.muaalem@gmail.com).

### هل أحتاج إلى إذن أو دفع لاستخدام النموذج؟

لا. يمكنك استخدام النموذج دون إذن منفصل أو رسوم، ما دمت تلتزم بشروط QML.

### هل يمكنني عرض الإعلانات؟

لا. لا يجوز أن يتضمن العمل أو أي مشتق أو أي منتج مشمول إعلانات أو شيفرة تقديم إعلانات أو تتبّعًا إعلانيًا أو بيع/مشاركة بيانات المستخدمين لأغراض إعلانية. ويبقى التحليلات العامة وتقارير الأعطال مسموحًا بها.

### هل يمكنني إعادة تدريب النموذج أو تكميمه أو تحويله؟

نعم، لكن النموذج الناتج يُعد مشتقًا ويظل خاضعًا لـ QML.

### هل يجب علي نشر الشيفرة المصدرية لتطبيقي؟

لا. QML ليست رخصة copyleft، لذا يمكنك إبقاء شيفرتك المصدرية خاصة. وعند توزيع العمل أو أي مشتق، يجب تضمين الترخيص الكامل وملف NOTICE والحفاظ على إشعارات الإسناد والإشارة إلى الملفات المعدّلة.

### هل تخضع مخرجات النموذج لترخيص QML؟

لا تخضع المخرجات نفسها لقيود QML. لكن لا يجوز تقديمها بديلاً عن معلّم متقن مجاز، وتظل متطلبات إشعار الذكاء الاصطناعي وأحكام الشريعة سارية على طريقة عرضها.

### هل QML هي نفسها Apache 2.0؟

لا. QML هي رخصة Apache 2.0 مع شروط إضافية، وتكون هذه الشروط هي المرجع عند التعارض. معرّف SPDX: `LicenseRef-QML-1.1`.

### ماذا يعني الالتزام بأحكام الشريعة الإسلامية؟

يشترط QML أن يلتزم كل استخدام وتعديل وتوزيع ونشر بأحكام الشريعة الإسلامية. وأي استخدام لا يلتزم بذلك غير مرخّص.
