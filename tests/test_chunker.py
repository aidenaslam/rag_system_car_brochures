"""Tests for the chunking module"""

import pandas as pd
import pytest

from rag_system_car_brochures.ingestion import chunker
from rag_system_car_brochures.ingestion.chunker import DocumentChunker


@pytest.fixture
def markdown_files(tmp_path):
    """Fixture for multiple markdown files across multiple brochures"""
    test_brochure_name1 = "test_1_modelx_v1"
    test_brochure_name2 = "test_2_modely_v2"
    test_path = tmp_path
    file_path1 = test_path / test_brochure_name1 / "page_001.md"
    file_path2 = test_path / test_brochure_name1 / "page_002.md"
    file_path3 = test_path / test_brochure_name2 / "page_001.md"

    file_path1.parent.mkdir(parents=True, exist_ok=True)
    file_path2.parent.mkdir(parents=True, exist_ok=True)
    file_path3.parent.mkdir(parents=True, exist_ok=True)

    file_path1.write_text(
        "# Section 1 for test_1_modelx_v1\n\n Information 1\n\n # Section 2 for test_1_modelx_v1\n\n Information 2"
    )
    file_path2.write_text(
        "# Section 3 for test_1_modelx_v1\n\n Information 3\n\n # Section 4 for test_1_modelx_v1\n\n Information 4"
    )
    file_path3.write_text(
        "# Section 1 for test_2_modely_v2\n\n Information 5\n\n # Section 2 for test_2_modely_v2\n\n Information 6"
    )
    return test_path, test_brochure_name1


@pytest.fixture
def manifest_brochure():
    """Fixture for a manifest brochure - the lookup file for brochures"""
    df = pd.DataFrame(
        {
            "car_manufacturer": ["Test_1", "Test_2"],
            "car_model": ["Model X", "Model Y"],
            "version": [1, 2],
            "powertrain": ["PHEV", "BEV"],
            "id": ["test_1_modelx_v1", "test_2_modely_v2"],
        }
    )
    return df


@pytest.fixture
def expected_chunks():
    expected = [
        {
            "header_1": "Section 1 for test_1_modelx_v1",
            "car_manufacturer": "Test_1",
            "car_model": "Model X",
            "brochure_id": "test_1_modelx_v1",
            "version": 1,
            "page": 1,
            "chunk_index": 0,
            "chunk_id": "test_1_modelx_v1_p001_c000",
            "page_content": "title: Test_1 Model X | text:",
        },
        {
            "header_1": "Section 2 for test_1_modelx_v1",
            "car_manufacturer": "Test_1",
            "car_model": "Model X",
            "brochure_id": "test_1_modelx_v1",
            "version": 1,
            "page": 1,
            "chunk_index": 1,
            "chunk_id": "test_1_modelx_v1_p001_c001",
            "page_content": "title: Test_1 Model X | text:",
        },
        {
            "header_1": "Section 3 for test_1_modelx_v1",
            "car_manufacturer": "Test_1",
            "car_model": "Model X",
            "brochure_id": "test_1_modelx_v1",
            "version": 1,
            "page": 2,
            "chunk_index": 0,
            "chunk_id": "test_1_modelx_v1_p002_c000",
            "page_content": "title: Test_1 Model X | text:",
        },
        {
            "header_1": "Section 4 for test_1_modelx_v1",
            "car_manufacturer": "Test_1",
            "car_model": "Model X",
            "brochure_id": "test_1_modelx_v1",
            "version": 1,
            "page": 2,
            "chunk_index": 1,
            "chunk_id": "test_1_modelx_v1_p002_c001",
            "page_content": "title: Test_1 Model X | text:",
        },
        {
            "header_1": "Section 1 for test_2_modely_v2",
            "car_manufacturer": "Test_2",
            "car_model": "Model Y",
            "brochure_id": "test_2_modely_v2",
            "version": 2,
            "page": 1,
            "chunk_index": 0,
            "chunk_id": "test_2_modely_v2_p001_c000",
            "page_content": "title: Test_2 Model Y | text:",
        },
        {
            "header_1": "Section 2 for test_2_modely_v2",
            "car_manufacturer": "Test_2",
            "car_model": "Model Y",
            "brochure_id": "test_2_modely_v2",
            "version": 2,
            "page": 1,
            "chunk_index": 1,
            "chunk_id": "test_2_modely_v2_p001_c001",
            "page_content": "title: Test_2 Model Y | text:",
        },
    ]
    return expected


def test_load_docs_one_brochure(markdown_files):
    """test to load markdown files for a single brochure"""
    input_dir, brochure_name = markdown_files
    documents = chunker.load_docs(brochure_name, input_dir)
    assert len(documents) == 2
    assert documents[0].page_content.startswith("# Section 1 for test_1_modelx_v1")
    assert documents[1].page_content.startswith("# Section 3 for test_1_modelx_v1")


def test_load_docs_all_documents(markdown_files):
    """test to load markdown files for all brochures"""
    input_dir, _ = markdown_files
    documents = chunker.load_docs("all", input_dir)
    assert len(documents) == 3
    assert documents[0].page_content.startswith("# Section 1 for test_1_modelx_v1")
    assert documents[1].page_content.startswith("# Section 3 for test_1_modelx_v1")
    assert documents[2].page_content.startswith("# Section 1 for test_2_modely_v2")


def test_load_docs_all_documents_raises_error(markdown_files):
    """test that no additional documents are loaded"""
    input_dir, brochure_name = markdown_files
    documents = chunker.load_docs(brochure_name, input_dir)
    with pytest.raises(IndexError):
        documents[2]


def test_load_docs_no_documents_raises_error(tmp_path):
    """test that a ValueError is raised when no documents are found"""
    input_dir = tmp_path / "v1"
    input_dir.mkdir()
    with pytest.raises(
        ValueError,
        match="No documents found to load for: missing_brochure in version: v1",
    ):
        chunker.load_docs("missing_brochure", input_dir)


def test_splitter():
    """test the markdown splitter"""
    splitter = chunker.create_markdown_splitter()
    text = "# Section 1\n\n Information 1\n\n # Section 2\n\n Information 2"
    sections = splitter.split_text(text)
    assert len(sections) == 2
    assert sections[0].metadata["header_1"] == "Section 1"
    assert sections[1].metadata["header_1"] == "Section 2"
    assert sections[0].page_content.startswith("# Section 1")
    assert sections[1].page_content.startswith("# Section 2")


def test_add_title_to_chunk():
    """Test that title and text format is correct for gemini embedder"""

    chunk = {
        "header_1": "Section 1 for test_1_modelx_v1",
        "car_manufacturer": "Test_1",
        "car_model": "Model X",
        "brochure_id": "test_1_modelx_v1",
        "version": 1,
        "page": 1,
        "chunk_index": 0,
        "chunk_id": "test_1_modelx_v1_p001_c000",
        "page_content": "# Section 1 for test_1_modelx_v1  \nInformation 1",
    }

    title_for_model = f"{chunk['car_manufacturer']} {chunk['car_model']}"
    result = chunker.add_title_to_chunk(chunk["page_content"], title=title_for_model)

    assert result.startswith("title: Test_1 Model X | text:")


def test_create_chunks_multiple_brochures(
    manifest_brochure, markdown_files, expected_chunks
):
    """test to create chunks from multiple markdown files"""
    input_dir, _ = markdown_files
    documents = chunker.load_docs("all", input_dir)
    splitter = chunker.create_markdown_splitter()
    chunks = DocumentChunker(splitter, manifest_brochure).create_chunks(documents)

    assert len(chunks) == len(expected_chunks)

    for chunk, exp in zip(chunks, expected_chunks):
        assert chunk.page_content.startswith(exp["page_content"])
        assert chunk.metadata["header_1"] == exp["header_1"]
        assert chunk.metadata["car_manufacturer"] == exp["car_manufacturer"]
        assert chunk.metadata["car_model"] == exp["car_model"]
        assert chunk.metadata["brochure_id"] == exp["brochure_id"]
        assert chunk.metadata["version"] == exp["version"]
        assert chunk.metadata["page"] == exp["page"]
        assert chunk.metadata["chunk_index"] == exp["chunk_index"]
        assert chunk.metadata["chunk_id"] == exp["chunk_id"]


def test_create_chunks_brochure_not_in_manifest_raises_error(
    manifest_brochure, markdown_files
):
    """test that a ValueError is raised when a brochure ID is not in the manifest"""
    input_dir, brochure_name = markdown_files
    documents = chunker.load_docs(brochure_name, input_dir)
    splitter = chunker.create_markdown_splitter()
    manifest = manifest_brochure[manifest_brochure["id"] != brochure_name]

    with pytest.raises(
        ValueError, match=f"Brochure '{brochure_name}' not found in manifest"
    ):
        DocumentChunker(splitter, manifest).create_chunks(documents)


def test_create_chunks_duplicate_brochure_in_manifest_raises_error(
    manifest_brochure, markdown_files
):
    """test that a ValueError is raised when a brochure ID is duplicated in the manifest"""
    input_dir, brochure_name = markdown_files
    documents = chunker.load_docs(brochure_name, input_dir)
    splitter = chunker.create_markdown_splitter()
    manifest = pd.concat([manifest_brochure, manifest_brochure])

    with pytest.raises(
        ValueError, match=f"Brochure '{brochure_name}' appears 2 times in manifest"
    ):
        DocumentChunker(splitter, manifest).create_chunks(documents)


@pytest.mark.parametrize(
    "file_name", ["notes.md", "page_001 copy.md", "page_001_002.md"]
)
def test_create_chunks_unexpected_filename_raises_error(
    manifest_brochure, tmp_path, file_name
):
    """test that a ValueError naming the file is raised for unexpected filenames"""
    brochure_name = "test_1_modelx_v1"
    file_path = tmp_path / brochure_name / file_name
    file_path.parent.mkdir()
    file_path.write_text("# Section 1\n\n Information 1")
    documents = chunker.load_docs(brochure_name, tmp_path)
    splitter = chunker.create_markdown_splitter()

    with pytest.raises(ValueError, match=f"Unexpected filename '.*{file_name}'"):
        DocumentChunker(splitter, manifest_brochure).create_chunks(documents)
