"""Fast-path PDF text extraction using pypdf.

Reads digital text-based PDFs in milliseconds and cleanly flags scanned/image-only,
encrypted, or unreadable PDFs so downstream routers can fall back to local Ollama VLM
or Needs_Review without crashing.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pypdf import PdfReader
from pypdf.errors import PdfReadError

# PDFs with fewer non-whitespace characters than this are treated as scanned/image PDFs.
MIN_TEXT_CHARS = 30
DEFAULT_MAX_PAGES = 10
DEFAULT_MAX_CHARS = 8000


@dataclass
class PDFExtractionResult:
    """Structured result from fast-path PDF text extraction."""

    path: Path
    text: str
    char_count: int
    page_count: int
    is_scanned: bool
    is_encrypted: bool
    elapsed_ms: float
    pdf_date: Optional[str] = None
    error: Optional[str] = None


_TILED_WATERMARK_RE = re.compile(r"(\b[\w\s/-]{2,25}?\b)(?:\s*\1){2,}", flags=re.IGNORECASE)


def _clean_extracted_text(text: str) -> str:
    """Remove tiled PDF watermarks (e.g. 'CAT 2023 ' repeated 100x) and blank noise lines."""
    # 1. Collapse repeated tiled watermarks
    cleaned = _TILED_WATERMARK_RE.sub(r"\1", text)
    # 2. Drop pure line-number/bullet noise lines (e.g., standalone '1', '2', '3' at top of scanned forms)
    lines = []
    for raw_line in cleaned.splitlines():
        s = re.sub(r"\s+", " ", raw_line).strip()
        if not s:
            continue
        if len(s) <= 2 and s.isdigit():
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def _parse_pdf_date(raw_date: Optional[str]) -> Optional[str]:
    """Convert a PDF metadata date like 'D:20240501123000+05'30'' into 'YYYY-MM-DD'."""
    if not raw_date:
        return None
    cleaned = str(raw_date).strip()
    if cleaned.startswith("D:"):
        cleaned = cleaned[2:]
    digits = "".join(ch for ch in cleaned[:8] if ch.isdigit())
    if len(digits) >= 8:
        return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
    if len(digits) >= 6:
        return f"{digits[0:4]}-{digits[4:6]}"
    if len(digits) >= 4:
        return digits[0:4]
    return None


def extract_pdf_text(
    file_path: str | Path,
    *,
    min_chars: int = MIN_TEXT_CHARS,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> PDFExtractionResult:
    """Extract selectable text from a PDF file.

    Returns an empty `text` string and `is_scanned=True` if the PDF contains fewer
    than `min_chars` characters of selectable text (indicating a scanned/image PDF).
    """
    path = Path(file_path)
    start = time.perf_counter()

    if not path.exists():
        return PDFExtractionResult(
            path=path,
            text="",
            char_count=0,
            page_count=0,
            is_scanned=False,
            is_encrypted=False,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            error=f"File not found: {path}",
        )

    try:
        reader = PdfReader(str(path))

        if reader.is_encrypted:
            # Try empty password (some PDFs are permission-locked only, not user-locked)
            try:
                decrypted = reader.decrypt("")
            except Exception:
                decrypted = 0
            if not decrypted:
                return PDFExtractionResult(
                    path=path,
                    text="",
                    char_count=0,
                    page_count=0,
                    is_scanned=False,
                    is_encrypted=True,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    error="PDF is password-protected",
                )

        page_count = len(reader.pages)
        meta = reader.metadata
        raw_date = None
        if meta:
            raw_date = meta.get("/CreationDate") or meta.get("/ModDate")
        pdf_date = _parse_pdf_date(raw_date)

        chunks: list[str] = []
        total_len = 0
        for page in reader.pages[:max_pages]:
            page_text = _clean_extracted_text(page.extract_text() or "")
            if page_text:
                chunks.append(page_text)
                total_len += len(page_text)
                if total_len >= max_chars:
                    break

        combined = "\n\n".join(chunks).strip()[:max_chars]
        meaningful_chars = len("".join(combined.split()))
        is_scanned = meaningful_chars < min_chars

        return PDFExtractionResult(
            path=path,
            text="" if is_scanned else combined,
            char_count=0 if is_scanned else len(combined),
            page_count=page_count,
            is_scanned=is_scanned,
            is_encrypted=False,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            pdf_date=pdf_date,
        )

    except (PdfReadError, Exception) as exc:
        return PDFExtractionResult(
            path=path,
            text="",
            char_count=0,
            page_count=0,
            is_scanned=False,
            is_encrypted=False,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            error=f"Failed to read PDF: {exc}",
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract text from a digital PDF using pypdf (returns empty text for scanned PDFs)."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument(
        "--preview",
        type=int,
        default=500,
        help="Max characters of extracted text to print (default: 500)",
    )
    args = parser.parse_args()

    result = extract_pdf_text(args.pdf_path)
    print(f"File:        {result.path.name}")
    print(f"Pages:       {result.page_count}")
    print(f"Time:        {result.elapsed_ms:.1f} ms")
    print(f"PDF Date:    {result.pdf_date or 'N/A'}")
    print(f"Encrypted:   {result.is_encrypted}")
    print(f"Scanned PDF: {result.is_scanned}")
    print(f"Chars:       {result.char_count}")
    if result.error:
        print(f"Error:       {result.error}")
        return 1
    if result.text:
        print("\n--- Extracted Text Preview ---")
        print(result.text[: args.preview])
    else:
        print("\n(Empty text returned — route to Ollama Vision fallback in Step 2.6)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
