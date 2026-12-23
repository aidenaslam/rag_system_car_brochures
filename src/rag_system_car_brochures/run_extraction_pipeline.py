"""Main entry point for extracting car brochures into markdown files."""

from pathlib import Path

import pandas as pd
import pymupdf
from dotenv import load_dotenv

from rag_system_car_brochures.ingestion import data_extractor

load_dotenv()


ROOT = Path(__file__).resolve().parents[2]


def select_brochures(
    manifest: pd.DataFrame, brochures_to_run: list[str] | str, version_dir: Path
) -> pd.DataFrame:
    """Select the brochures that still need extracting for a version.

    Args:
        manifest: Lookup table of brochures, with one row per brochure.
        brochures_to_run: Either "all" or a list of brochure IDs.
        version_dir: Output folder of the version. A brochure that already has a
            folder in it is left out.

    Returns:
        The manifest rows of the brochures to extract.
    """
    if brochures_to_run != "all":
        manifest = manifest[manifest["id"].isin(brochures_to_run)]

    already_extracted = manifest["id"].map(lambda id_: (version_dir / id_).exists())
    for brochure_id in manifest.loc[already_extracted, "id"]:
        print(f"{version_dir.name} of {brochure_id} already exists. Skipping it.")

    return manifest[~already_extracted]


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
    input_dir = ROOT / "raw_data"
    version_dir = ROOT / "markdown_files" / version_num

    manifest = pd.read_csv(input_dir / "manifest.csv")
    brochures = select_brochures(manifest, brochures_to_run, version_dir)

    print(f"Running extraction for {len(brochures)} brochure(s)")
    print(f"version_num: {version_num}")

    for row in brochures.itertuples(index=False):
        print(f"Processing: {row.car_manufacturer} {row.car_model}")

        pdf_dir = Path(input_dir, row.file_name)
        car_brochure = pymupdf.open(pdf_dir)
        markdown_files = data_extractor.extract_text_brochure(car_brochure, row)

        print("Writing markdown files")
        data_extractor.write_pages(markdown_files, version_dir / row.id)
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
