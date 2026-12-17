"""Main entry point for extracting car brochures into markdown files."""

from pathlib import Path

import pandas as pd
import pymupdf
from dotenv import load_dotenv

from rag_system_car_brochures.ingestion import data_extractor

load_dotenv()


ROOT = Path(__file__).resolve().parents[2]


def run_extraction(version_num: str, brochures_to_run: list[str] | str) -> None:
    """Extract the specified brochures and save their pages as markdown files.

    Brochures that already have an output folder for this version are skipped. A
    brochure's files are only written once all of its pages have been extracted.

    Args:
        version_num: Data processing version to save the files under, e.g. "v3".
        brochures_to_run: Either "all" or a list of brochure IDs, e.g.
            ["byd_atto2ev_v1"].

    Raises:
        RuntimeError: If a page cannot be extracted. The remaining brochures are not
            processed.
    """
    manifest = pd.read_csv(ROOT / "raw_data" / "manifest.csv")
    if brochures_to_run != "all":
        manifest = manifest[manifest["id"].isin(brochures_to_run)]

    print(f"Running extraction for {len(manifest)} brochure(s)")
    print(f"version_num: {version_num}")

    input_dir = ROOT / "raw_data"
    output_dir = ROOT / "markdown_files"

    for row in manifest.itertuples(index=False):
        print(f"Processing: {row.car_manufacturer} {row.car_model}")

        markdown_output_dir = Path(output_dir, version_num, row.id)
        if markdown_output_dir.exists():
            print(
                f"{version_num} of extraction for {row.id} already exists. Stopping execution."
            )
            continue

        pdf_dir = Path(input_dir, row.file_name)
        car_brochure = pymupdf.open(pdf_dir)
        markdown_files = data_extractor.extract_text_brochure(car_brochure, row)

        print("Writing markdown files")
        data_extractor.write_pages(markdown_files, markdown_output_dir)
    print("Extraction completed")


def main(version_num: str, brochures_to_run: list[str] | str) -> None:
    """Run the extraction process.

    Args:
        version_num: Data processing version to save the files under, e.g. "v3".
        brochures_to_run: Either "all" or a list of brochure IDs.
    """
    run_extraction(version_num, brochures_to_run)


if __name__ == "__main__":
    # version number for the extraction
    version_num = "v3"
    # either "all" or specific brochure IDs to run as a list e.g. ["byd_atto2ev_v1"]
    brochures_to_run = ["byd_atto2ev_v1", "byd_atto2dm-i_v3"]
    main(version_num, brochures_to_run)
