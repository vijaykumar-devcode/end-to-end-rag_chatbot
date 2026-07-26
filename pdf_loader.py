"""
PDF Loader module for the RAG Chatbot.

Handles single and multi-PDF document loading, text extraction, page metadata
assignment (1-indexed page numbers, document names), and validation.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Union

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import pypdf

from utils import validate_pdf_file

logger = logging.getLogger(__name__)


def validate_pdf_content(file_path: Union[str, Path]) -> Tuple[bool, str]:
    """
    Validate PDF content integrity before attempting loading.

    Detects missing files, empty files, corrupted structures, or encryption.

    Args:
        file_path (Union[str, Path]): Path to the PDF file.

    Returns:
        Tuple[bool, str]: (is_valid, status_message)
    """
    return validate_pdf_file(file_path)


def load_single_pdf(file_path: Union[str, Path]) -> List[Document]:
    """
    Load a single PDF file and extract pages as LangChain Document objects.

    Metadata attached to each document:
      - 'source': Name of the PDF file (e.g., 'document.pdf')
      - 'file_path': Full file path string
      - 'page': 1-indexed page number (integer)

    Args:
        file_path (Union[str, Path]): Path to the target PDF file.

    Returns:
        List[Document]: List of extracted LangChain Document objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is invalid or empty.
        PermissionError: If file read permissions are denied.
        RuntimeError: If document extraction fails.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Validate file integrity
    is_valid, msg = validate_pdf_content(path)
    if not is_valid:
        raise ValueError(f"Cannot load invalid PDF '{path.name}': {msg}")

    documents: List[Document] = []
    file_name = path.name

    try:
        loader = PyPDFLoader(str(path))
        raw_docs = loader.load()

        for doc in raw_docs:
            raw_page = doc.metadata.get("page", 0)
            # PyPDFLoader usually reports 0-indexed page numbers
            page_number = int(raw_page) + 1 if isinstance(raw_page, int) else 1

            doc.metadata["source"] = file_name
            doc.metadata["file_path"] = str(path)
            doc.metadata["page"] = page_number

            documents.append(doc)

        logger.info("Successfully loaded %d page(s) from '%s'", len(documents), file_name)
        return documents

    except (PermissionError, FileNotFoundError) as pe:
        logger.error("Access error reading PDF %s: %s", path, str(pe))
        raise
    except Exception as err:
        logger.warning("PyPDFLoader failed for '%s', attempting direct PyPDF fallback: %s", file_name, err)
        # Fallback using direct pypdf reader if PyPDFLoader encounters an unexpected issue
        try:
            reader = pypdf.PdfReader(str(path))
            fallback_docs: List[Document] = []

            for idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": file_name,
                            "file_path": str(path),
                            "page": idx + 1,
                        },
                    )
                    fallback_docs.append(doc)

            if not fallback_docs:
                raise ValueError(f"No readable text content extracted from '{file_name}'.")

            logger.info("Fallback loaded %d page(s) from '%s'", len(fallback_docs), file_name)
            return fallback_docs

        except Exception as fallback_err:
            logger.error("Failed to load PDF '%s': %s", file_name, str(fallback_err))
            raise RuntimeError(f"Error extracting text from PDF '{file_name}': {fallback_err}") from fallback_err


def load_multiple_pdfs(file_paths: List[Union[str, Path]]) -> List[Document]:
    """
    Process multiple PDF files and combine all extracted pages into a single document list.

    Errors in individual files are logged, and invalid files are skipped so that
    processing of valid files can continue seamlessly.

    Args:
        file_paths (List[Union[str, Path]]): List of paths to PDF files.

    Returns:
        List[Document]: Combined list of Document objects from all valid PDFs.
    """
    combined_documents: List[Document] = []
    successful_count = 0
    failed_count = 0

    if not file_paths:
        logger.warning("No file paths provided to load_multiple_pdfs.")
        return combined_documents

    for path in file_paths:
        try:
            docs = load_single_pdf(path)
            combined_documents.extend(docs)
            successful_count += 1
        except Exception as err:
            failed_count += 1
            logger.error("Skipping failed PDF document '%s': %s", path, str(err))

    logger.info(
        "PDF Loading Complete. Total pages loaded: %d (Successful files: %d, Failed files: %d)",
        len(combined_documents),
        successful_count,
        failed_count,
    )
    return combined_documents
