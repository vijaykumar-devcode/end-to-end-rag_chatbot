"""
Utility module for the RAG Chatbot.

Provides environment loading, directory creation, file validation,
saving uploaded files, and message formatting helpers.
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dotenv import load_dotenv
import pypdf

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Default directories required by the project
DEFAULT_DIRECTORIES: List[Path] = [
    BASE_DIR / "uploaded_files",
    BASE_DIR / "vector_store",
    BASE_DIR / "data",
]


def load_environment() -> Dict[str, str]:
    """
    Load environment variables from a .env file.

    Returns:
        Dict[str, str]: Dictionary containing 'GOOGLE_API_KEY' and 'GEMINI_MODEL'.
    """
    load_dotenv(dotenv_path=BASE_DIR / ".env")

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()

    if not api_key:
        logger.warning("GOOGLE_API_KEY is missing from environment or .env file.")

    return {
        "GOOGLE_API_KEY": api_key,
        "GEMINI_MODEL": model_name if model_name else "gemini-3.5-flash",
    }


def ensure_directories(custom_dirs: Optional[List[Path]] = None) -> List[Path]:
    """
    Ensure required directories exist. Creates them if missing.

    Args:
        custom_dirs (Optional[List[Path]]): Optional list of directory paths to create.

    Returns:
        List[Path]: List of ensured directory paths.
    """
    dirs_to_create = custom_dirs if custom_dirs is not None else DEFAULT_DIRECTORIES
    created_dirs: List[Path] = []

    for directory in dirs_to_create:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            created_dirs.append(directory)
            logger.info("Directory verified/created: %s", directory)
        except Exception as err:
            logger.error("Failed to create directory %s: %s", directory, str(err))
            raise RuntimeError(f"Could not create required directory '{directory}': {err}") from err

    return created_dirs


def sanitize_filename(filename: str) -> str:
    """
    Sanitize input filename to avoid path traversal and invalid character issues.

    Args:
        filename (str): Original filename.

    Returns:
        str: Cleaned and safe filename.
    """
    cleaned_name = os.path.basename(filename)
    cleaned_name = re.sub(r"[^\w\.-]", "_", cleaned_name)
    return cleaned_name or "document.pdf"


def is_valid_pdf_extension(filename: str) -> bool:
    """
    Check if the file has a valid .pdf extension.

    Args:
        filename (str): Name of the file.

    Returns:
        bool: True if file extension is .pdf (case insensitive).
    """
    return filename.lower().endswith(".pdf")


def validate_pdf_file(file_path_or_bytes: Union[str, Path, bytes]) -> Tuple[bool, str]:
    """
    Validate if a file/bytes buffer is a valid, readable, non-empty PDF document.

    Args:
        file_path_or_bytes (Union[str, Path, bytes]): File path or raw bytes content.

    Returns:
        Tuple[bool, str]: (is_valid, error_or_success_message)
    """
    try:
        if isinstance(file_path_or_bytes, (str, Path)):
            path = Path(file_path_or_bytes)
            if not path.exists():
                return False, f"File does not exist at path: {path}"
            if path.stat().st_size == 0:
                return False, f"File '{path.name}' is empty (0 bytes)."

            reader = pypdf.PdfReader(str(path))
        elif isinstance(file_path_or_bytes, bytes):
            if len(file_path_or_bytes) == 0:
                return False, "Provided file content is empty (0 bytes)."

            import io
            reader = pypdf.PdfReader(io.BytesIO(file_path_or_bytes))
        else:
            return False, "Unsupported file input type."

        if reader.is_encrypted:
            try:
                # Attempt default empty password decryption
                reader.decrypt("")
            except Exception:
                return False, "PDF is encrypted and password-protected."

        num_pages = len(reader.pages)
        if num_pages == 0:
            return False, "PDF file contains 0 pages."

        return True, f"Valid PDF with {num_pages} pages."

    except pypdf.errors.PdfReadError as pdf_err:
        logger.error("PdfReadError during validation: %s", str(pdf_err))
        return False, f"Corrupted or invalid PDF structure: {pdf_err}"
    except Exception as err:
        logger.error("Unexpected error during PDF validation: %s", str(err))
        return False, f"PDF validation failed: {err}"


def save_uploaded_file(file_bytes: bytes, original_filename: str, target_dir: Path) -> Path:
    """
    Safely save uploaded bytes to disk, generating a unique path if a duplicate exists.

    Args:
        file_bytes (bytes): Raw bytes of the file.
        original_filename (str): Name of the uploaded file.
        target_dir (Path): Directory where file should be saved.

    Returns:
        Path: Absolute path to the saved file.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(original_filename)

    base_path = target_dir / safe_name
    dest_path = base_path

    counter = 1
    stem = base_path.stem
    suffix = base_path.suffix

    while dest_path.exists():
        dest_path = target_dir / f"{stem}_{counter}{suffix}"
        counter += 1

    with open(dest_path, "wb") as f:
        f.write(file_bytes)

    logger.info("Saved uploaded file to %s", dest_path)
    return dest_path


def format_error_message(error: Union[Exception, str]) -> str:
    """
    Format error messages cleanly for UI or log presentation.

    Args:
        error (Union[Exception, str]): Error object or string message.

    Returns:
        str: Formatted error string.
    """
    msg = str(error).strip()
    return f"❌ Error: {msg}"


def format_success_message(message: str) -> str:
    """
    Format success messages cleanly for UI presentation.

    Args:
        message (str): Success details.

    Returns:
        str: Formatted success string.
    """
    return f"✅ Success: {message.strip()}"
