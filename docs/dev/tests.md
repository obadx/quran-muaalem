# الاختبارات

هناك موقعان للاختبارات:

- المعلّم القرآني: `tests/`
- Quran Transcript: `quran-transcript/tests/`

## تشغيل pytest

من جذر المستودع:

```bash
pytest
```

خيار إضافي (انظر `tests/conftest.py`):

```bash
pytest --skip-slow
```

يُشغّل CI الاختبارات على Python 3.10–3.15 باستخدام `uv sync --locked`، أي أن
الاختبارات تعتمد على `uv.lock` نفسه. يحتوي القفل على نسخ مختلفة من بعض الحزم
حسب إصدار Python (مثل PyTorch وNumPy وSciPy) لأن تلك الحزم لا تدعم 3.10
و3.15 في الإصدار نفسه.

للتحقق من الطرفين محليًا:

```bash
uv sync --locked --python 3.10 --extra test --extra engine
uv sync --locked --python 3.15 --extra test --extra engine
```

لاختبارات التطبيق (تحتاج إضافة `engine`):

```bash
uv run --extra engine pytest tests/test_app_types.py -q
```

ولمشروع `quran-transcript` يمكن التشغيل من مجلده:

```bash
cd quran-transcript
pytest
```

## ملاحظة حول سكربتات الاختبار

بعض الملفات في كلا المجلدين عبارة عن سكربتات يدوية تعمل فقط تحت `__main__`. هذه مفيدة للاستكشاف لكنها لا تُنفّذ تلقائيًا عبر pytest. إذا أردتها اختبارات آلية، حوّلها إلى دوال pytest وأضف Fixtures مناسبة.
