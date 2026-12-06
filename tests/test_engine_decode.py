import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi import HTTPException

pytest.importorskip("litserve")

from quran_muaalem.engine.serve import QuranMuaalemAPI  # noqa: E402

ASSETS = Path(__file__).parent.parent / "assets"
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg is required"
)


@pytest.fixture()
def api():
    api = QuranMuaalemAPI.__new__(QuranMuaalemAPI)
    api.sampling_rate = 16000
    api.max_audio_seconds = 15
    return api


def _huge_header_flac() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(16000, dtype=np.float32), 16000, format="FLAC")

    data = bytearray(buffer.getvalue())
    packed = int.from_bytes(data[18:26], "big")
    total_samples = (packed & ~((1 << 36) - 1)) | ((1 << 36) - 1)
    data[18:26] = total_samples.to_bytes(8, "big")
    return bytes(data)


def test_empty_audio_is_rejected(api):
    with pytest.raises(HTTPException) as exc:
        api._load_audio(b"")

    assert exc.value.status_code == 400


def test_non_audio_file_is_rejected(api):
    with pytest.raises(HTTPException) as exc:
        api._load_audio(b"not audio")

    assert exc.value.status_code == 400


@needs_ffmpeg
def test_corrupt_header_falls_back_to_ffmpeg(api):
    audio, sr = api._load_audio(_huge_header_flac())

    assert audio.size == 16000
    assert sr == 16000


@needs_ffmpeg
def test_m4a_falls_back_to_ffmpeg(api, tmp_path):
    m4a_path = tmp_path / "mobile.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(ASSETS / "test.wav"),
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(m4a_path),
        ],
        check=True,
    )

    audio, sr = api._load_audio(m4a_path.read_bytes())

    assert audio.size > 0
    assert sr == 16000


@needs_ffmpeg
def test_too_long_audio_is_rejected(api):
    with pytest.raises(HTTPException) as exc:
        api._load_audio((ASSETS / "fatiha_long_track.wav").read_bytes())

    assert exc.value.status_code == 413


def test_valid_audio_is_loaded(api):
    audio, sr = api._load_audio((ASSETS / "test.wav").read_bytes())

    assert audio.size > 0
    assert sr == 16000


def test_engine_cpu_setup_uses_float32(monkeypatch):
    api = QuranMuaalemAPI.__new__(QuranMuaalemAPI)
    api.model_name_or_path = "dummy"
    api.dtype = torch.bfloat16

    class DummyModel:
        def to(self, device, dtype):
            self.dtype = dtype

        def eval(self):
            pass

    monkeypatch.setattr(
        "quran_muaalem.engine.serve.AutoFeatureExtractor.from_pretrained",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "quran_muaalem.engine.serve.Wav2Vec2BertForMultilevelCTC.from_pretrained",
        lambda *args, **kwargs: DummyModel(),
    )

    api.setup("cpu")

    assert api.dtype == torch.float32


def test_muaalem_cpu_uses_float32(monkeypatch):
    import quran_muaalem.inference as inference

    class DummyModel:
        def to(self, device, dtype):
            self.dtype = dtype

    monkeypatch.setattr(
        inference.Wav2Vec2BertForMultilevelCTC,
        "from_pretrained",
        lambda *args, **kwargs: DummyModel(),
    )
    monkeypatch.setattr(
        inference.MultiLevelTokenizer,
        "__init__",
        lambda self, *args, **kwargs: None,
    )
    monkeypatch.setattr(
        inference.AutoFeatureExtractor,
        "from_pretrained",
        lambda *args, **kwargs: None,
    )

    model = inference.Muaalem(device="cpu")

    assert model.dtype == torch.float32
