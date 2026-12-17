"""Unified Smart File Router for the Smart Folder Organizer.

Inspects every file and routes it along the fastest accurate offline path:
1. Deterministic extension routing (from rules.yaml): Videos, Audio, Installers,
   non-zip Archives, Ebooks, Design & Fonts, Code & Scripts (instant, zero AI cost).
2. Safe .zip unpacking: extracts inner files and recursively routes each one.
3. Digital PDFs: pypdf fast-path (~50ms); auto-falls back to local Ollama VLM
   (`qwen2.5vl:3b`) only when selectable text < 30 chars (scanned PDFs).
4. Office & Plain Text/HTML/EML: pure-Python extraction (~10-20ms).
5. Images (.png, .jpg, .heic, ...): EXIF date extraction + local Ollama VLM.
6. Unrecognized / encrypted / corrupt files: cleanly flagged for Needs_Review.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

# Support running both as `python -m src.reader` and `python src/reader.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.extract_image import IMAGE_EXTENSIONS, extract_image_details
from src.extract_office import (
    OFFICE_EXTENSIONS,
    TEXT_EXTENSIONS,
    extract_office_or_text,
    is_extractable_archive,
    safe_extract_archive,
)
from src.extract_pdf import extract_pdf_text

DEFAULT_RULES_PATH = _PROJECT_ROOT / "rules.yaml"

_MONTH_MAP = {
    "jan": "01",
    "feb": "02",
    "mar": "03",
    "apr": "04",
    "may": "05",
    "jun": "06",
    "jul": "07",
    "aug": "08",
    "sep": "09",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}


@dataclass
class FileReadResult:
    """Unified output produced by the Smart Router for downstream classification/organizing."""

    path: Path
    route: str  # "deterministic" | "ai_text" | "ai_vision" | "needs_review"
    extractor: str  # "by_extension" | "pypdf" | "ollama_vision" | "office" | "text" | "unsupported" | "zip_error"
    text: str
    sha256: str
    date_hint: str
    date_source: str  # "exif" | "pdf_meta" | "doc_meta" | "filename" | "mtime"
    is_image: bool
    parent_folder: str
    elapsed_ms: float
    deterministic_category: Optional[str] = None
    deterministic_folder: Optional[str] = None
    source_archive: Optional[Path] = None
    error: Optional[str] = None


def load_rules(rules_path: str | Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    """Load and parse rules.yaml."""
    with open(rules_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_extension_map(rules: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map lowercase file extensions -> (category_key, target_folder) for by_extension rules."""
    ext_map: dict[str, tuple[str, str]] = {}
    categories = rules.get("categories") or {}
    for cat_key, cfg in categories.items():
        if isinstance(cfg, dict) and cfg.get("routing") == "by_extension":
            folder = str(cfg.get("folder", cat_key))
            for ext in cfg.get("extensions") or []:
                ext_map[str(ext).lower()] = (cat_key, folder)
    return ext_map


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 content hash for exact-duplicate detection."""
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while chunk := fh.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return ""


def extract_filename_date(filename: str) -> Optional[str]:
    """Extract YYYY-MM-DD, YYYY-MM, or YYYY date from a filename (ignoring Adobe Scan timestamps)."""
    stem = Path(filename).stem
    # Ignore scanner-generated dates like "Adobe Scan 26-Apr-2024" so true doc dates win
    if stem.lower().startswith("adobe scan"):
        return None

    # 1. YYYY-MM-DD or YYYY_MM_DD
    m = re.search(r"(?<!\d)(19\d{2}|20\d{2})[-_](\d{2})[-_](\d{2})(?!\d)", stem)
    if m:
        y, mo, d = m.groups()
        if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            return f"{y}-{mo}-{d}"

    # 2. DD-MM-YYYY or DD_MM_YYYY
    m = re.search(r"(?<!\d)(\d{2})[-_](\d{2})[-_](19\d{2}|20\d{2})(?!\d)", stem)
    if m:
        a, b, y = m.groups()
        ai, bi = int(a), int(b)
        if 1 <= bi <= 12 and 1 <= ai <= 31:
            return f"{y}-{b}-{a}"
        if 1 <= ai <= 12 and 1 <= bi <= 31:
            return f"{y}-{a}-{b}"

    # 3. DD-Mon-YYYY (e.g., 02-Jul-2024)
    m = re.search(
        r"(?<!\d)(\d{1,2})[-_ ](jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-_ ](19\d{2}|20\d{2})(?!\d)",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        d, mon, y = m.groups()
        mo = _MONTH_MAP[mon.lower()[:3]]
        return f"{y}-{mo}-{int(d):02d}"

    # 4. Mon_YYYY (e.g., FEB_2024)
    m = re.search(
        r"(?<![a-z])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[-_ ](19\d{2}|20\d{2})(?!\d)",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        mon, y = m.groups()
        return f"{y}-{_MONTH_MAP[mon.lower()[:3]]}"

    # 5. M_YYYY or MM_YYYY (e.g., payslip_4_2024)
    m = re.search(r"(?<!\d)(\d{1,2})[-_](19\d{2}|20\d{2})(?!\d)", stem)
    if m:
        mo_i = int(m.group(1))
        if 1 <= mo_i <= 12:
            return f"{m.group(2)}-{mo_i:02d}"

    # 6. Standalone 4-digit year (e.g., 2017.pdf or 2023-24)
    m = re.search(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", stem)
    if m:
        return m.group(1)

    return None


def file_modified_date(path: Path) -> str:
    """Return file modified date as YYYY-MM-DD."""
    try:
        ts = path.stat().st_mtime
        return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    except OSError:
        return "0000-00-00"


def _resolve_date_hint(
    path: Path,
    *,
    exif_date: Optional[str] = None,
    pdf_date: Optional[str] = None,
    doc_date: Optional[str] = None,
) -> tuple[str, str]:
    if exif_date:
        return exif_date, "exif"
    fn_date = extract_filename_date(path.name)
    if fn_date:
        return fn_date, "filename"
    if doc_date:
        return doc_date, "doc_meta"
    if pdf_date:
        return pdf_date, "pdf_meta"
    return file_modified_date(path), "mtime"


def read_file(
    file_path: str | Path,
    *,
    rules: Optional[dict[str, Any]] = None,
    rules_path: str | Path = DEFAULT_RULES_PATH,
    enable_vision: bool = True,
    zip_staging_root: Optional[Path] = None,
    source_archive: Optional[Path] = None,
) -> list[FileReadResult]:
    """Read and route a single file (returns multiple results if a .zip archive is unpacked)."""
    path = Path(file_path)
    start = time.perf_counter()
    active_rules = rules if rules is not None else load_rules(rules_path)
    ext_map = build_extension_map(active_rules)

    if not path.exists() or not path.is_file():
        return [
            FileReadResult(
                path=path,
                route="needs_review",
                extractor="unsupported",
                text="",
                sha256="",
                date_hint="0000-00-00",
                date_source="mtime",
                is_image=False,
                parent_folder=path.parent.name,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                source_archive=source_archive,
                error=f"File does not exist: {path}",
            )
        ]

    suffix = path.suffix.lower()
    parent_folder = source_archive.parent.name if source_archive else path.parent.name

    # 1. Safe Archive unpacking (.zip, .tar, .tar.gz, .tgz, .tar.bz2, .tar.xz) -> recursively route inner files
    archive_cfg = active_rules.get("archives") or {}
    archive_exts = {e.lower() for e in (archive_cfg.get("supported_extensions") or [".zip"])}
    if archive_cfg.get("unzip_enabled", True) and is_extractable_archive(path, archive_exts) and source_archive is None:
        staging_base = zip_staging_root or Path(tempfile.mkdtemp(prefix="sfo_archive_"))
        extract_dir = staging_base / path.stem
        zres = safe_extract_archive(
            path,
            extract_dir,
            max_files=int(archive_cfg.get("max_extracted_files", 100)),
            max_mb=int(archive_cfg.get("max_extracted_mb", 500)),
        )
        if zres.error or not zres.extracted_files:
            date_hint, date_src = _resolve_date_hint(path)
            return [
                FileReadResult(
                    path=path,
                    route="needs_review",
                    extractor="zip_error",
                    text="",
                    sha256=compute_sha256(path),
                    date_hint=date_hint,
                    date_source=date_src,
                    is_image=False,
                    parent_folder=parent_folder,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    error=zres.error or "ZIP archive was empty",
                )
            ]

        nested_results: list[FileReadResult] = []
        for inner_file in sorted(zres.extracted_files):
            nested_results.extend(
                read_file(
                    inner_file,
                    rules=active_rules,
                    enable_vision=enable_vision,
                    zip_staging_root=staging_base,
                    source_archive=path,
                )
            )
        return nested_results

    sha256 = compute_sha256(path)

    # 2. Deterministic extension routing from rules.yaml (Videos, Audio, Installers, Archives, Ebooks, Design, Code)
    if suffix in ext_map:
        cat_key, folder = ext_map[suffix]
        date_hint, date_src = _resolve_date_hint(path)
        return [
            FileReadResult(
                path=path,
                route="deterministic",
                extractor="by_extension",
                text="",
                sha256=sha256,
                date_hint=date_hint,
                date_source=date_src,
                is_image=False,
                parent_folder=parent_folder,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                deterministic_category=cat_key,
                deterministic_folder=folder,
                source_archive=source_archive,
            )
        ]

    # 3. PDFs: pypdf fast-path first, Ollama Vision fallback only for scanned PDFs
    if suffix == ".pdf":
        pdf_res = extract_pdf_text(path)
        if pdf_res.is_encrypted or (pdf_res.error and not pdf_res.is_scanned):
            date_hint, date_src = _resolve_date_hint(path, pdf_date=pdf_res.pdf_date)
            return [
                FileReadResult(
                    path=path,
                    route="needs_review",
                    extractor="pypdf",
                    text="",
                    sha256=sha256,
                    date_hint=date_hint,
                    date_source=date_src,
                    is_image=False,
                    parent_folder=parent_folder,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    source_archive=source_archive,
                    error=pdf_res.error,
                )
            ]

        if not pdf_res.is_scanned and pdf_res.text:
            date_hint, date_src = _resolve_date_hint(path, pdf_date=pdf_res.pdf_date)
            return [
                FileReadResult(
                    path=path,
                    route="ai_text",
                    extractor="pypdf",
                    text=pdf_res.text,
                    sha256=sha256,
                    date_hint=date_hint,
                    date_source=date_src,
                    is_image=False,
                    parent_folder=parent_folder,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    source_archive=source_archive,
                )
            ]

        # Scanned PDF -> Vision fallback
        if not enable_vision:
            date_hint, date_src = _resolve_date_hint(path, pdf_date=pdf_res.pdf_date)
            return [
                FileReadResult(
                    path=path,
                    route="ai_vision",
                    extractor="ollama_vision_skipped",
                    text="",
                    sha256=sha256,
                    date_hint=date_hint,
                    date_source=date_src,
                    is_image=False,
                    parent_folder=parent_folder,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    source_archive=source_archive,
                )
            ]

        vis_res = extract_image_details(path)
        date_hint, date_src = _resolve_date_hint(path, pdf_date=pdf_res.pdf_date)
        return [
            FileReadResult(
                path=path,
                route="needs_review" if vis_res.error else "ai_vision",
                extractor="ollama_vision",
                text=vis_res.summary,
                sha256=sha256,
                date_hint=date_hint,
                date_source=date_src,
                is_image=False,
                parent_folder=parent_folder,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                source_archive=source_archive,
                error=vis_res.error,
            )
        ]

    # 4. Office documents & plain text / HTML / EML
    if suffix in OFFICE_EXTENSIONS or suffix in TEXT_EXTENSIONS:
        doc_res = extract_office_or_text(path)
        date_hint, date_src = _resolve_date_hint(path, doc_date=doc_res.doc_date)
        return [
            FileReadResult(
                path=path,
                route="needs_review" if (doc_res.error or not doc_res.text.strip()) else "ai_text",
                extractor=doc_res.extractor,
                text=doc_res.text,
                sha256=sha256,
                date_hint=date_hint,
                date_source=date_src,
                is_image=False,
                parent_folder=parent_folder,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                source_archive=source_archive,
                error=doc_res.error or (None if doc_res.text.strip() else "Empty document"),
            )
        ]

    # 5. Images (.png, .jpg, .heic, ...)
    if suffix in IMAGE_EXTENSIONS:
        if not enable_vision:
            from PIL import Image
            from src.extract_image import extract_exif_date

            exif_date = None
            try:
                with Image.open(path) as img:
                    exif_date = extract_exif_date(img)
            except Exception:
                pass
            date_hint, date_src = _resolve_date_hint(path, exif_date=exif_date)
            return [
                FileReadResult(
                    path=path,
                    route="ai_vision",
                    extractor="ollama_vision_skipped",
                    text="",
                    sha256=sha256,
                    date_hint=date_hint,
                    date_source=date_src,
                    is_image=True,
                    parent_folder=parent_folder,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    source_archive=source_archive,
                )
            ]

        vis_res = extract_image_details(path)
        date_hint, date_src = _resolve_date_hint(path, exif_date=vis_res.exif_date)
        return [
            FileReadResult(
                path=path,
                route="needs_review" if vis_res.error else "ai_vision",
                extractor="ollama_vision",
                text=vis_res.summary,
                sha256=sha256,
                date_hint=date_hint,
                date_source=date_src,
                is_image=True,
                parent_folder=parent_folder,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                source_archive=source_archive,
                error=vis_res.error,
            )
        ]

    # 6. Unknown / unsupported files -> safe fallback to Needs_Review
    date_hint, date_src = _resolve_date_hint(path)
    return [
        FileReadResult(
            path=path,
            route="needs_review",
            extractor="unsupported",
            text="",
            sha256=sha256,
            date_hint=date_hint,
            date_source=date_src,
            is_image=False,
            parent_folder=parent_folder,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            source_archive=source_archive,
            error=f"Unsupported file extension: {suffix or '(none)'}",
        )
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified Smart Router: reads PDFs, images, Office, text, ZIPs, videos, audio, installers, etc."
    )
    parser.add_argument("paths", nargs="+", help="One or more file paths to read and route")
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Path to rules.yaml")
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip calling Ollama VLM (fast routing dry-check for images/scanned PDFs)",
    )
    parser.add_argument("--preview", type=int, default=220, help="Max text preview characters")
    args = parser.parse_args()

    rules = load_rules(args.rules)
    for raw_path in args.paths:
        results = read_file(raw_path, rules=rules, enable_vision=not args.no_vision)
        for res in results:
            archive_note = f" (from {res.source_archive.name})" if res.source_archive else ""
            print(f"File:        {res.path.name}{archive_note}")
            print(f"Route:       {res.route}  |  Extractor: {res.extractor}  |  {res.elapsed_ms:.1f} ms")
            if res.deterministic_folder:
                print(f"Target:      {res.deterministic_folder}/ ({res.deterministic_category})")
            print(f"Date Hint:   {res.date_hint} ({res.date_source})  |  SHA-256: {res.sha256[:12]}")
            if res.error:
                print(f"Error:       {res.error}")
            elif res.text:
                snippet = " ".join(res.text.split())[: args.preview]
                print(f"Content:     {snippet}")
            print("-" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
