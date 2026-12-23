"""Tests for the data extraction module"""

import pytest
from google.genai import types

from rag_system_car_brochures.ingestion.data_extractor import (
    get_page_text,
    write_pages,
)


def create_response(text, finish_reason):
    """Create a model response for one page. No text means no content parts"""
    parts = [] if text is None else [types.Part(text=text)]
    candidate = types.Candidate(
        content=types.Content(role="model", parts=parts), finish_reason=finish_reason
    )
    return types.GenerateContentResponse(candidates=[candidate])


def test_write_pages_names_files_by_page_number(tmp_path):
    """Test that the file names have the page_NNN format that the chunker needs"""
    pages = {2: "# Price\n\nFrom £30,000", 10: "# Safety\n\nSix airbags"}
    out_dir = tmp_path / "v1" / "toyota_corolla_v1"

    write_pages(pages, out_dir)

    files = {path.name: path.read_text(encoding="utf-8") for path in out_dir.iterdir()}
    assert files == {"page_002.md": pages[2], "page_010.md": pages[10]}


def test_get_page_text_returns_text_of_finished_page():
    """Test that the text of a finished page is returned unchanged"""
    response = create_response("# Safety\n\nSix airbags", types.FinishReason.STOP)

    assert get_page_text(response, "toyota_corolla_v1", 2) == (
        "# Safety\n\nSix airbags"
    )


@pytest.mark.parametrize(
    ("text", "finish_reason"),
    [
        pytest.param(
            "# Safety\n\nSix air", types.FinishReason.MAX_TOKENS, id="cut off"
        ),
        pytest.param(None, types.FinishReason.RECITATION, id="blocked"),
        pytest.param(None, types.FinishReason.STOP, id="finished without text"),
    ],
)
def test_get_page_text_raises_error_when_page_is_incomplete(text, finish_reason):
    """Test that incomplete text is never returned, so it cannot be saved"""
    response = create_response(text, finish_reason)

    with pytest.raises(RuntimeError, match="toyota_corolla_v1 page 2"):
        get_page_text(response, "toyota_corolla_v1", 2)
