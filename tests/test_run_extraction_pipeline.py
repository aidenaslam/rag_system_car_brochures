"""Tests for the extraction pipeline"""

import pandas as pd
import pytest

from rag_system_car_brochures.run_extraction_pipeline import select_brochures


@pytest.fixture
def manifest():
    """Fixture for a manifest with two brochures"""
    return pd.DataFrame(
        {
            "car_manufacturer": ["Toyota", "Honda"],
            "car_model": ["Corolla", "Civic"],
            "id": ["toyota_corolla_v1", "honda_civic_v1"],
        }
    )


@pytest.mark.parametrize(
    ("brochures_to_run", "expected_ids"),
    [
        (["honda_civic_v1"], ["honda_civic_v1"]),
        ("all", ["toyota_corolla_v1", "honda_civic_v1"]),
    ],
)
def test_select_brochures_returns_requested_brochures(
    tmp_path, manifest, brochures_to_run, expected_ids
):
    """Test that only the requested brochures are selected"""
    selected = select_brochures(manifest, brochures_to_run, tmp_path / "v1")

    assert selected["id"].tolist() == expected_ids


@pytest.mark.parametrize(
    ("version_num", "expected_ids"),
    [
        ("v1", ["honda_civic_v1"]),
        ("v2", ["toyota_corolla_v1", "honda_civic_v1"]),
    ],
)
def test_select_brochures_leaves_out_brochures_already_extracted_for_the_version(
    tmp_path, manifest, version_num, expected_ids
):
    """Test that a brochure is extracted once per version"""
    (tmp_path / "v1" / "toyota_corolla_v1").mkdir(parents=True)

    selected = select_brochures(manifest, "all", tmp_path / version_num)

    assert selected["id"].tolist() == expected_ids
