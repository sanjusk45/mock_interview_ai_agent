# utils/file_reader.py
"""
"File reader" half of the upload pipeline.

Takes the raw bytes of whatever file the user uploaded (.txt, .pdf, .docx)
and turns it into plain text. It does NOT try to understand the content —
that's the AI agent's job (see utils.question_ai.extract_questions_with_ai).
This module only answers: "what does the file say?"
"""

import io
import os


class UnsupportedFileType(Exception):
    pass


def _read_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def _read_pdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError(
            "PDF support requires the 'pypdf' package. Install it with: "
            "pip install pypdf"
        ) from e

    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text = []
    for page in reader.pages:
        try:
            pages_text.append(page.extract_text() or "")
        except Exception:
            # A single malformed page shouldn't kill the whole upload —
            # skip it and keep whatever text the other pages gave us.
            continue
    return "\n".join(pages_text)


def _read_docx(file_bytes: bytes) -> str:
    try:
        import docx
    except ImportError as e:
        raise RuntimeError(
            "DOCX support requires the 'python-docx' package. Install it "
            "with: pip install python-docx"
        ) from e

    document = docx.Document(io.BytesIO(file_bytes))
    parts = [p.text for p in document.paragraphs]

    # Also pull text out of any tables (question banks are often tabular:
    # one column for the question, one for options, etc.)
    for table in document.tables:
        for row in table.rows:
            cells_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells_text:
                parts.append(" | ".join(cells_text))

    return "\n".join(parts)


EXTENSION_READERS = {
    ".txt": _read_txt,
    ".pdf": _read_pdf,
    ".docx": _read_docx,
}


def extract_text(filename: str, file_bytes: bytes) -> str:
    """
    Extract plain text from an uploaded file based on its extension.
    Raises UnsupportedFileType for anything not in EXTENSION_READERS.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    reader = EXTENSION_READERS.get(ext)
    if reader is None:
        raise UnsupportedFileType(
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Supported types: {', '.join(EXTENSION_READERS)}"
        )
    text = reader(file_bytes)
    if not text or not text.strip():
        raise ValueError(
            "Could not extract any readable text from this file "
            "(it may be a scanned/image-only PDF)."
        )
    return text