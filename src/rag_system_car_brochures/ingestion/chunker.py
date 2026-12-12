"""Module for loading brochure markdown files and splitting them into chunks."""

import re
from pathlib import Path

import pandas as pd
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter


def load_docs(brochures_to_load, input_dir):
    """Load brochure markdown files."""
    if brochures_to_load == "all":
        glob_pattern = "**"
    else:
        glob_pattern = brochures_to_load

    # Load markdown files
    loader = DirectoryLoader(
        path=input_dir,
        glob=f"{glob_pattern}/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    documents = [
        doc for doc in documents if "test" not in Path(doc.metadata["source"]).parts
    ]
    documents.sort(key=lambda d: d.metadata["source"])

    if len(documents) == 0:
        version_num = str(input_dir).split("/")[-1]
        raise ValueError(
            f"No documents found to load for: {brochures_to_load} in version: {version_num}"
        )

    return documents


def create_markdown_splitter():
    """Create a splitter that splits markdown on its headers."""
    # Chunk Documents using Markdown Splitter
    headers_to_split_on = [
        ("#", "header_1"),
        ("##", "header_2"),
        ("###", "header_3"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,  # Keep headers in the chunk otherwise we lose meaning
    )

    return splitter


# def create_chunks(documents, splitter, manifest):
#     """
#     """
#     # For each document create chunks, add metadata, and append to a list
#     document_chunks = []
#     for doc in documents:
#         # Get brochure ID
#         source_path = Path(doc.metadata["source"])
#         brochure_id = source_path.parts[-2]
#         manifest_brochure = manifest[manifest["id"] == brochure_id]
#         page_number = int(source_path.stem.replace("page_",""))

#         # Create chunks
#         chunks = (splitter.split_text(doc.page_content))

#         # Add metadata for each chunk
#         for chunk_index, chunk in enumerate(chunks):
#             chunk.metadata.update(doc.metadata)
#             chunk.metadata.update({
#                 "car_manufacturer": manifest_brochure.car_manufacturer.iloc[0],
#                 "car_model": manifest_brochure.car_model.iloc[0],
#                 "brochure_id": brochure_id,
#                 "version": int(manifest_brochure.version.iloc[0]),
#                 "page": page_number,
#                 "chunk_index": chunk_index,
#                 "chunk_id": (
#                     f"{brochure_id}_p{page_number:03d}_c{chunk_index:03d}"
#                 ),
#             })

#             # Append individual chunks rather than lists of chunks
#             document_chunks.append(chunk)

#     return document_chunks


class DocumentChunker:
    """Class encapsulating document chunking functionality for car brochures."""

    def __init__(self, splitter: MarkdownHeaderTextSplitter, manifest: pd.DataFrame):
        """Initialize the document chunker class."""
        self.splitter = splitter
        self.manifest = manifest

    def create_chunks(self, documents: list[Document]) -> list[Document]:
        """Create chunks for the documents using the provided splitter and manifest.

        Each chunk will have metadata added based on the brochure information.
        """
        document_chunks = []
        for doc in documents:
            source_path = Path(doc.metadata["source"])
            brochure_id = source_path.parts[-2]  # TODO replace logic with Path
            manifest_brochure = self.manifest[self.manifest["id"] == brochure_id]
            if len(manifest_brochure) == 0:
                raise ValueError(f"Brochure '{brochure_id}' not found in manifest")
            if len(manifest_brochure) > 1:
                raise ValueError(
                    f"Brochure '{brochure_id}' appears {len(manifest_brochure)} times "
                    "in manifest, expected 1"
                )
            match = re.fullmatch(r"page_(\d+)", source_path.stem)
            if match is None:
                raise ValueError(
                    f"Unexpected filename '{source_path}', "
                    "expected format 'page_NNN.md'"
                )
            page_number = int(match.group(1))

            chunks = self.splitter.split_text(doc.page_content)

            for chunk_index, chunk in enumerate(chunks):
                chunk.metadata.update(doc.metadata)
                chunk.metadata.update(
                    {
                        "car_manufacturer": manifest_brochure.car_manufacturer.iloc[0],
                        "car_model": manifest_brochure.car_model.iloc[0],
                        "brochure_id": brochure_id,
                        "version": int(manifest_brochure.version.iloc[0]),
                        "page": page_number,
                        "chunk_index": chunk_index,
                        "chunk_id": (
                            f"{brochure_id}_p{page_number:03d}_c{chunk_index:03d}"
                        ),
                    }
                )
                document_chunks.append(chunk)

        return document_chunks
