"""Module for extracting car brochure pages into markdown with a Gemini model."""

from pathlib import Path
from typing import Any

import pymupdf
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

client = genai.Client(enterprise=True, project="data-science-467722", location="global")

CONTENT_PROMPT = """
This document contains information about car features for {car_manufacturer} {car_model}. The information is presented 
in different ways. 

For example, if there are symbols used to indicate which features belong to which models, 
convert the symbols into text which highlight clearly whether a model has this feature or not, and where specified
if it is the default option. Do not output the symbols into the text or display a legend of the symbols.

For example Yes can indicate the model has the feature and No can indicate the model does not have this feature. 
If there is an additional symbol for optional or Not Available, then encode those into text too. 

For regular tables with figures regarding the features of the car, ensure to use the appropriate units where it 
is provided, and use the same format to organise for each car model what the information is.

If there are important notes about the car outside of tables, extract them too and use the same format to 
correctly identify if the information affects the car model.

Output the results using markdown format using sentences. Use the appropriate headers from the document to 
separate sections. Do not use as a header the car manufacturer and car model or any synonymns of Features, 
Specifications.

Only use the facts contained in the document and do not make up information. Do not output any tables.
"""


def write_pages(pages: dict[int, str], out_dir: Path) -> None:
    """Write each page of a brochure to its own markdown file.

    Files are named page_NNN.md, e.g. page_002.md.

    Args:
        pages: Markdown text of each page, keyed by page number.
        out_dir: Folder to write the files in. Created if it does not exist.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for page_num, text in pages.items():
        (out_dir / f"page_{page_num:03d}.md").write_text(text, encoding="utf-8")


def get_page_text(
    response: genai.types.GenerateContentResponse, brochure_id: str, page_num: int
) -> str:
    """Get the text of a page from the model's response.

    Args:
        response: Response of the model for a single page.
        brochure_id: ID of the brochure, used in the error message.
        page_num: Page number, used in the error message.

    Returns:
        The markdown text of the page.

    Raises:
        RuntimeError: If the model did not finish the page or returned no text.
    """
    finish_reason = response.candidates[0].finish_reason
    if finish_reason != genai.types.FinishReason.STOP or response.text is None:
        raise RuntimeError(
            f"Extraction failed for {brochure_id} page {page_num}: "
            f"finish reason {finish_reason}"
        )
    return response.text


def extract_text_brochure(car_brochure: pymupdf.Document, row: Any) -> dict[int, str]:
    """Extract the text of each brochure page as markdown.

    Each page is sent to the model as a single-page PDF. Pages without a text layer,
    such as image-only pages, are skipped.

    Args:
        car_brochure: Open PDF of the brochure.
        row: Manifest row of the brochure, as returned by DataFrame.itertuples. Must
            have the attributes id, car_manufacturer and car_model.

    Returns:
        The markdown text of each extracted page, keyed by page number (starting
        at 1).

    Raises:
        RuntimeError: If the model does not finish a page or returns no text for it.
    """
    car_manufacturer = row.car_manufacturer
    car_model = row.car_model

    markdown_files = {}
    for page in car_brochure:
        page_num = page.number + 1
        print(f"Processing page number: {page_num}")

        # Store single page in pdf
        single_page = pymupdf.open()
        single_page.insert_pdf(car_brochure, from_page=page.number, to_page=page.number)
        pdf_bytes = single_page.tobytes()
        single_page.close()

        if not len(page.get_text()):
            print("Skipping empty page")
            continue

        # Extract text from single page from model
        page_part = genai.types.Part.from_bytes(
            data=pdf_bytes, mime_type="application/pdf"
        )
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                page_part,
                CONTENT_PROMPT.format(
                    car_manufacturer=car_manufacturer, car_model=car_model
                ),
            ],
        )

        # Crash before anything is written if the page did not finish
        markdown_files[page_num] = get_page_text(response, row.id, page_num)

    return markdown_files
