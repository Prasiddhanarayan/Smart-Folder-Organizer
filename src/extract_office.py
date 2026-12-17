"""Pure-Python text extraction for Office docs, plain text/emails, and safe ZIP unpacking.

Handles .docx, .xlsx, .pptx, .txt, .md, .csv, .tsv, .json, .xml, .html/.htm, .eml,
and .rtf in milliseconds without LLM vision overhead, plus zip-slip & zip-bomb safe
extraction for .zip archives.
"""

from __future__ import annotations

import email
from email import policy
from html.parser import HTMLParser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import re
import tarfile
import time
import zipfile

DEFAULT_MAX_CHARS = 8000

OFFICE_EXTENSIONS = {".docx", ".xlsx", ".pptx"}
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".xml",
    ".html",
    ".htm",
    ".eml",
    ".rtf",
}


@dataclass
class DocExtractionResult:
    """Structured result from Office or plain-text extraction."""

    path: Path
    text: str
    char_count: int
    extractor: str
    elapsed_ms: float
    doc_date: Optional[str] = None
    error: Optional[str] = None


@dataclass
class ZipExtractionResult:
    """Structured result from safe ZIP archive unpacking."""

    archive_path: Path
    extract_dir: Path
    extracted_files: list[Path]
    skipped_entries: int
    elapsed_ms: float
    error: Optional[str] = None


class _HTMLTextExtractor(HTMLParser):
    """Minimal built-in HTML to plain-text stripper."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return "\n".join(self._chunks)


def _read_docx(path: Path, max_chars: int) -> str:
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = []
    total = 0

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)
            total += len(text)
            if total >= max_chars:
                return "\n".join(parts)[:max_chars]

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
                total += len(row_text)
                if total >= max_chars:
                    return "\n".join(parts)[:max_chars]

    return "\n".join(parts)[:max_chars]


def _read_xlsx(path: Path, max_chars: int, max_sheets: int = 5, max_rows: int = 100) -> str:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    parts: list[str] = []
    total = 0
    try:
        for sheet_name in wb.sheetnames[:max_sheets]:
            ws = wb[sheet_name]
            parts.append(f"[Sheet: {sheet_name}]")
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx >= max_rows:
                    break
                cells = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if cells:
                    line = " | ".join(cells)
                    parts.append(line)
                    total += len(line)
                    if total >= max_chars:
                        return "\n".join(parts)[:max_chars]
    finally:
        wb.close()
    return "\n".join(parts)[:max_chars]


def _read_pptx(path: Path, max_chars: int) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    parts: list[str] = []
    total = 0
    for idx, slide in enumerate(prs.slides, start=1):
        slide_lines: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    slide_lines.append(txt)
            elif getattr(shape, "has_table", False) and shape.table:
                for row in shape.table.rows:
                    row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                    if row_txt:
                        slide_lines.append(row_txt)
        if slide_lines:
            block = f"[Slide {idx}]\n" + "\n".join(slide_lines)
            parts.append(block)
            total += len(block)
            if total >= max_chars:
                return "\n\n".join(parts)[:max_chars]
    return "\n\n".join(parts)[:max_chars]


def _read_eml(path: Path, max_chars: int) -> tuple[str, Optional[str]]:
    raw = path.read_bytes()
    msg = email.message_from_bytes(raw, policy=policy.default)
    headers = [
        f"From: {msg.get('From', '')}",
        f"To: {msg.get('To', '')}",
        f"Date: {msg.get('Date', '')}",
        f"Subject: {msg.get('Subject', '')}",
    ]
    body_text = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain" and not part.get_filename():
                body_text = part.get_content()
                break
        if not body_text:
            for part in msg.walk():
                if part.get_content_type() == "text/html" and not part.get_filename():
                    parser = _HTMLTextExtractor()
                    parser.feed(str(part.get_content()))
                    body_text = parser.get_text()
                    break
    else:
        body_text = str(msg.get_content())
        if msg.get_content_type() == "text/html":
            parser = _HTMLTextExtractor()
            parser.feed(body_text)
            body_text = parser.get_text()

    doc_date = None
    date_header = msg.get("Date")
    if date_header:
        try:
            dt = email.utils.parsedate_to_datetime(date_header)
            if dt:
                doc_date = dt.strftime("%Y-%m-%d")
        except Exception:
            pass

    combined = "\n".join(headers) + "\n\n" + body_text.strip()
    return combined[:max_chars], doc_date


def _read_plain_text(path: Path, max_chars: int) -> str:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")

    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(text)
        return parser.get_text()[:max_chars]
    if suffix == ".rtf":
        # Lightweight RTF control-word stripper
        cleaned = re.sub(r"\\[a-z]+-?\d* ?|[{}]", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip()[:max_chars]
    return text.strip()[:max_chars]


def extract_office_or_text(
    file_path: str | Path, *, max_chars: int = DEFAULT_MAX_CHARS
) -> DocExtractionResult:
    """Extract text from Office documents (.docx/.xlsx/.pptx) or plain-text/HTML/EML files."""
    path = Path(file_path)
    start = time.perf_counter()

    if not path.exists():
        return DocExtractionResult(
            path=path,
            text="",
            char_count=0,
            extractor="office",
            elapsed_ms=(time.perf_counter() - start) * 1000,
            error=f"File not found: {path}",
        )

    suffix = path.suffix.lower()
    doc_date: Optional[str] = None
    extractor = "office" if suffix in OFFICE_EXTENSIONS else "text"

    try:
        if suffix == ".docx":
            text = _read_docx(path, max_chars)
        elif suffix == ".xlsx":
            text = _read_xlsx(path, max_chars)
        elif suffix == ".pptx":
            text = _read_pptx(path, max_chars)
        elif suffix == ".eml":
            text, doc_date = _read_eml(path, max_chars)
        elif suffix in TEXT_EXTENSIONS:
            text = _read_plain_text(path, max_chars)
        else:
            return DocExtractionResult(
                path=path,
                text="",
                char_count=0,
                extractor="unsupported",
                elapsed_ms=(time.perf_counter() - start) * 1000,
                error=f"Unsupported document extension: {suffix}",
            )

        return DocExtractionResult(
            path=path,
            text=text,
            char_count=len(text),
            extractor=extractor,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            doc_date=doc_date,
        )
    except Exception as exc:
        return DocExtractionResult(
            path=path,
            text="",
            char_count=0,
            extractor=extractor,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            error=f"Failed to read {suffix} file: {exc}",
        )


def safe_extract_zip(
    zip_path: str | Path,
    dest_dir: str | Path,
    *,
    max_files: int = 100,
    max_mb: int = 500,
) -> ZipExtractionResult:
    """Safely unpack a .zip archive with zip-slip, zip-bomb, and macOS junk guards."""
    src = Path(zip_path)
    target_root = Path(dest_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    extracted: list[Path] = []
    skipped = 0
    total_bytes = 0
    max_bytes = max_mb * 1024 * 1024

    try:
        with zipfile.ZipFile(src, "r") as zf:
            infos = zf.infolist()
            file_infos = [i for i in infos if not i.is_dir()]

            for info in file_infos:
                parts = Path(info.filename).parts
                # Skip macOS metadata folders and hidden AppleDouble / .DS_Store files
                if (
                    "__MACOSX" in parts
                    or info.filename.endswith(".DS_Store")
                    or Path(info.filename).name.startswith("._")
                ):
                    skipped += 1
                    continue

                if len(extracted) >= max_files:
                    return ZipExtractionResult(
                        archive_path=src,
                        extract_dir=target_root,
                        extracted_files=extracted,
                        skipped_entries=skipped,
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                        error=f"ZIP exceeds max_extracted_files limit ({max_files})",
                    )

                total_bytes += info.file_size
                if total_bytes > max_bytes:
                    return ZipExtractionResult(
                        archive_path=src,
                        extract_dir=target_root,
                        extracted_files=extracted,
                        skipped_entries=skipped,
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                        error=f"ZIP exceeds max_extracted_mb limit ({max_mb} MB)",
                    )

                # Zip-slip protection: ensure resolved target remains inside target_root
                dest_path = (target_root / info.filename).resolve()
                if not str(dest_path).startswith(str(target_root) + "/") and dest_path != target_root:
                    skipped += 1
                    continue

                # Encrypted zip entry check (flag bit 0x1)
                if info.flag_bits & 0x1:
                    return ZipExtractionResult(
                        archive_path=src,
                        extract_dir=target_root,
                        extracted_files=extracted,
                        skipped_entries=skipped,
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                        error="ZIP archive is password-protected",
                    )

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as member_src, open(dest_path, "wb") as member_dst:
                    member_dst.write(member_src.read())
                extracted.append(dest_path)

        return ZipExtractionResult(
            archive_path=src,
            extract_dir=target_root,
            extracted_files=extracted,
            skipped_entries=skipped,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    except (zipfile.BadZipFile, RuntimeError, Exception) as exc:
        return ZipExtractionResult(
            archive_path=src,
            extract_dir=target_root,
            extracted_files=extracted,
            skipped_entries=skipped,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            error=f"Failed to extract ZIP: {exc}",
        )


def safe_extract_tar(
    tar_path: str | Path,
    dest_dir: str | Path,
    *,
    max_files: int = 100,
    max_mb: int = 500,
) -> ZipExtractionResult:
    """Safely unpack .tar/.tar.gz/.tgz/.tar.bz2/.tar.xz with tar-slip & size guards."""
    src = Path(tar_path)
    target_root = Path(dest_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    extracted: list[Path] = []
    skipped = 0
    total_bytes = 0
    max_bytes = max_mb * 1024 * 1024

    try:
        with tarfile.open(src, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                if (
                    "__MACOSX" in parts
                    or member.name.endswith(".DS_Store")
                    or Path(member.name).name.startswith("._")
                ):
                    skipped += 1
                    continue

                if len(extracted) >= max_files:
                    return ZipExtractionResult(
                        archive_path=src,
                        extract_dir=target_root,
                        extracted_files=extracted,
                        skipped_entries=skipped,
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                        error=f"Archive exceeds max_extracted_files limit ({max_files})",
                    )

                total_bytes += member.size
                if total_bytes > max_bytes:
                    return ZipExtractionResult(
                        archive_path=src,
                        extract_dir=target_root,
                        extracted_files=extracted,
                        skipped_entries=skipped,
                        elapsed_ms=(time.perf_counter() - start) * 1000,
                        error=f"Archive exceeds max_extracted_mb limit ({max_mb} MB)",
                    )

                dest_path = (target_root / member.name).resolve()
                if not str(dest_path).startswith(str(target_root) + "/") and dest_path != target_root:
                    skipped += 1
                    continue

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                extracted_stream = tf.extractfile(member)
                if extracted_stream is not None:
                    with extracted_stream, open(dest_path, "wb") as out_fh:
                        out_fh.write(extracted_stream.read())
                    extracted.append(dest_path)

        return ZipExtractionResult(
            archive_path=src,
            extract_dir=target_root,
            extracted_files=extracted,
            skipped_entries=skipped,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    except (tarfile.TarError, OSError, Exception) as exc:
        return ZipExtractionResult(
            archive_path=src,
            extract_dir=target_root,
            extracted_files=extracted,
            skipped_entries=skipped,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            error=f"Failed to extract TAR archive: {exc}",
        )


def is_extractable_archive(path: Path, supported_extensions: set[str]) -> bool:
    """Match single (.zip, .tgz) and compound (.tar.gz, .tar.bz2, .tar.xz) archive extensions."""
    name_lower = path.name.lower()
    return any(name_lower.endswith(ext.lower()) for ext in supported_extensions)


def safe_extract_archive(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    max_files: int = 100,
    max_mb: int = 500,
) -> ZipExtractionResult:
    """Dispatch safe extraction for .zip or .tar/.tar.gz/.tgz/.tar.bz2/.tar.xz archives."""
    src = Path(archive_path)
    if src.name.lower().endswith(".zip"):
        return safe_extract_zip(src, dest_dir, max_files=max_files, max_mb=max_mb)
    return safe_extract_tar(src, dest_dir, max_files=max_files, max_mb=max_mb)
