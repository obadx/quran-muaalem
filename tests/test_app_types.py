import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic_settings")
pytest.importorskip("multipart")

from fastapi import Depends, FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from quran_transcript import ReciterError  # noqa: E402

from quran_muaalem.app.serve import app  # noqa: E402
from quran_muaalem.app.types import (  # noqa: E402
    CorrectRecitationResponse,
    correct_recitation_form_dependency,
)


@pytest.fixture()
def moshaf_client():
    test_app = FastAPI()

    @test_app.post("/moshaf")
    def read_moshaf(
        moshaf=Depends(correct_recitation_form_dependency()),
    ):
        return {"madd_alleen_len": moshaf.madd_alleen_len}

    return TestClient(test_app)


def test_madd_alleen_len_accepts_form_value(moshaf_client):
    response = moshaf_client.post(
        "/moshaf",
        data={"madd_alleen_len": "6", "madd_aared_len": "6"},
    )

    assert response.status_code == 200
    assert response.json() == {"madd_alleen_len": 6}


def test_omitted_madd_alleen_len_follows_madd_aared_len(moshaf_client):
    response = moshaf_client.post("/moshaf", data={"madd_aared_len": "2"})

    assert response.status_code == 200
    assert response.json() == {"madd_alleen_len": 2}


def test_response_errors_use_library_reciter_error():
    annotation = CorrectRecitationResponse.model_fields["errors"].annotation

    assert annotation == list[ReciterError]


def test_openapi_contains_reciter_error_schemas():
    schemas = app.openapi()["components"]["schemas"]

    assert {
        "ReciterError",
        "ExplainedTajweedRule",
        "MultiLangText",
        "TajweedRuleType",
    } <= schemas.keys()
