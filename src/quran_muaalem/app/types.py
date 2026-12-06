from inspect import Parameter, Signature
from typing import Any, get_args

from fastapi import Form
from pydantic import BaseModel, Field
from quran_transcript import ReciterError, SifaOutput, default_moshaf
from quran_transcript.phonetics.moshaf_attributes import (
    MoshafAttributes,
    get_moshaf_literal_values,
)

DEFAULT_MOSHAF = default_moshaf


class PhonemesSearchSpanApp(BaseModel):
    """Represents a position in the Uthmani Quran text (App version)."""

    sura_idx: int = Field(description="Sura number (1-114)")
    aya_idx: int = Field(description="Aya number within the sura")
    uthmani_word_idx: int = Field(
        description="0-based index of the word within the aya"
    )
    uthmani_char_idx: int = Field(description="0-based character index within the word")
    phonemes_idx: int = Field(description="0-based index in the phoneme sequence")


class SearchResultResponse(BaseModel):
    """Result of a phonetic search match."""

    start: PhonemesSearchSpanApp = Field(description="Start position of the match")
    end: PhonemesSearchSpanApp = Field(
        description="End position of the match (exclusive)"
    )
    uthmani_text: str = Field(description="Matched Uthmani text snippet")


class SearchResponse(BaseModel):
    """Response from the search/voice endpoint."""

    phonemes: str = Field(description="Phonetic representation of the input audio")
    results: list[SearchResultResponse] = Field(description="List of search results")
    message: str | None = Field(
        default=None, description="Optional message (e.g., no results found)"
    )


class TranscriptResponse(BaseModel):
    """Response from the /transcript endpoint."""

    phonemes: str = Field(description="Phonetic transcription from audio")
    sifat: list[SifaOutput] | None = Field(
        default=None,
        description="Sifa (attributes) - currently not implemented, always None",
    )


class CorrectRecitationResponse(BaseModel):
    """Response from the correct-recitation endpoint."""

    start: PhonemesSearchSpanApp = Field(description="Start position of the match")
    end: PhonemesSearchSpanApp = Field(
        description="End position of the match (exclusive)"
    )
    predicted_phonemes: str = Field(description="Phonetic text from audio prediction")
    reference_phonemes: str = Field(
        description="Reference phonetic text from Uthmani using MoshafAttributes"
    )
    uthmani_text: str = Field(description="Matched Uthmani text snippet")
    errors: list[ReciterError] = Field(
        description=(
            "Recitation errors returned directly by "
            "quran_transcript.explain_error"
        )
    )


class CorrectRecitationNoMatchResponse(BaseModel):
    """Response returned when no matching Quran span is found."""

    predicted_phonemes: str = Field(
        description="Phonetic text from audio prediction"
    )
    message: str = Field(
        description="Reason why matching failed"
    )


def correct_recitation_form_dependency(default_moshaf=DEFAULT_MOSHAF):
    """
    Generates a dependency that extracts each field of MoshafAttributes
    from multipart/form-data fields, converts the strings to the correct
    Python types, and builds a MoshafAttributes instance.
    """
    parameters: list[Parameter] = []
    defaults = default_moshaf.model_dump()
    literal_values_by_name: dict[str, tuple[Any, ...]] = {}
    optional_names: set[str] = set()

    for name, field in MoshafAttributes.model_fields.items():
        default = defaults[name]
        try:
            literal_values = get_moshaf_literal_values(name)
        except TypeError:
            parameters.append(
                Parameter(
                    name=name,
                    kind=Parameter.KEYWORD_ONLY,
                    default=Form(default, description=field.description),
                    annotation=field.annotation,
                )
            )
            continue

        literal_values_by_name[name] = literal_values
        allows_none = type(None) in get_args(field.annotation)
        if allows_none:
            optional_names.add(name)

        parameters.append(
            Parameter(
                name=name,
                kind=Parameter.KEYWORD_ONLY,
                default=Form(
                    None if allows_none else str(default),
                    description=field.description,
                    json_schema_extra={"enum": [str(v) for v in literal_values]},
                ),
                annotation=str | None if allows_none else str,
            )
        )

    sig = Signature(parameters)

    def dependency(**kwargs):
        converted = defaults.copy()
        for name in optional_names:
            if name not in kwargs:
                converted[name] = None

        for name, raw_value in kwargs.items():
            literal_values = literal_values_by_name.get(name)
            if literal_values is None:
                converted[name] = raw_value
                continue
            if raw_value is None or raw_value == "":
                if name in optional_names:
                    converted[name] = None
                continue
            converted[name] = type(literal_values[0])(raw_value)

        return MoshafAttributes(**converted)

    dependency.__signature__ = sig
    dependency.__name__ = "correct_recitation_form_dependency"
    return dependency
