"""Local Vision-Language extraction for images and scanned PDFs via Ollama.

Supports standard images, iPhone HEIC/HEIF photos, and scanned PDFs (rendered
to images via pypdfium2). Extracts EXIF date metadata before resizing, then
sends compact RGB frames to local Ollama `qwen2.5vl:3b` for 100% offline reading.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pypdfium2 as pdfium
from PIL import ExifTags, Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_VISION_MODEL = "qwen2.5vl:3b"
DEFAULT_MAX_DIM = 480
DEFAULT_MAX_PDF_PAGES = 1
DEFAULT_TIMEOUT_SEC = 90

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".heic",
    ".heif",
    ".tiff",
    ".tif",
    ".bmp",
    ".gif",
}

VISION_PROMPT = """Analyze this image concisely in 3 short bullet points:
- Type: DOCUMENT/SCAN (receipt, bill, ID, marksheet, offer/relieving/resignation letter, ticket), SCREENSHOT (general UI/chat), PERSONAL PHOTO (people), or CINEMATIC PHOTO (scenic/non-face).
- Details: Document title/purpose, issuer/vendor, visible date (YYYY-MM-DD or YYYY-MM), amount (if any), and 1-2 sentence text summary.
- People/Scene: Number of faces visible (0, 1, 2, or 3+) and brief visual description.
Only state what is clearly visible."""

_EXIF_DATE_TAG_NAMES = ("DateTimeOriginal", "DateTimeDigitized", "DateTime")
_EXIF_NAME_TO_ID = {name: tag_id for tag_id, name in ExifTags.TAGS.items()}


@dataclass
class ImageExtractionResult:
    """Structured result from local Ollama Vision extraction."""

    path: Path
    summary: str
    model: str
    elapsed_sec: float
    exif_date: Optional[str] = None
    width: int = 0
    height: int = 0
    pages_rendered: int = 0
    error: Optional[str] = None


def extract_exif_date(image: Image.Image) -> Optional[str]:
    """Extract YYYY-MM-DD from EXIF DateTimeOriginal / DateTimeDigitized / DateTime."""
    try:
        exif = image.getexif()
        if not exif:
            return None
        # Check main IFD and Exif sub-IFD (tag 0x8769)
        sub_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        for tag_name in _EXIF_DATE_TAG_NAMES:
            tag_id = _EXIF_NAME_TO_ID.get(tag_name)
            if tag_id is None:
                continue
            raw = sub_ifd.get(tag_id) or exif.get(tag_id)
            if raw:
                date_part = str(raw).strip().split(" ")[0]
                normalized = date_part.replace(":", "-")
                if len(normalized) == 10 and normalized[4] == "-" and normalized[7] == "-":
                    return normalized
    except Exception:
        return None
    return None


def _image_to_base64_jpeg(image: Image.Image, max_dim: int = DEFAULT_MAX_DIM) -> str:
    """Apply EXIF orientation, resize to max_dim, and encode as base64 JPEG."""
    img = ImageOps.exif_transpose(image)
    if img.mode not in ("RGB", "L"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background.paste(rgba, mask=rgba.split()[-1])
            img = background
        else:
            img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")

    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_pdf_pages(
    pdf_path: Path, max_pages: int = DEFAULT_MAX_PDF_PAGES, dpi: int = 150
) -> list[Image.Image]:
    """Render up to max_pages of a PDF to PIL Images using pypdfium2."""
    images: list[Image.Image] = []
    scale = dpi / 72.0
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total = min(len(doc), max_pages)
        for idx in range(total):
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                images.append(bitmap.to_pil().copy())
            finally:
                page.close()
    finally:
        doc.close()
    return images


def _call_ollama_vision(
    encoded_images: list[str],
    *,
    prompt: str = VISION_PROMPT,
    model: str = DEFAULT_VISION_MODEL,
    url: str = OLLAMA_CHAT_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> str:
    """Send base64 images to local Ollama /api/chat and return the response text."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": encoded_images,
                }
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 1024, "num_predict": 140},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    message = data.get("message") or {}
    return str(message.get("content", "")).strip()


def extract_image_details(
    file_path: str | Path,
    *,
    model: str = DEFAULT_VISION_MODEL,
    prompt: str = VISION_PROMPT,
    max_dim: int = DEFAULT_MAX_DIM,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> ImageExtractionResult:
    """Read an image or scanned PDF via local Ollama VLM (`qwen2.5vl:3b`)."""
    path = Path(file_path)
    start = time.perf_counter()

    if not path.exists():
        return ImageExtractionResult(
            path=path,
            summary="",
            model=model,
            elapsed_sec=time.perf_counter() - start,
            error=f"File not found: {path}",
        )

    suffix = path.suffix.lower()
    exif_date: Optional[str] = None
    width = 0
    height = 0
    pages_rendered = 0
    encoded_images: list[str] = []

    try:
        if suffix == ".pdf":
            pil_pages = _render_pdf_pages(path, max_pages=max_pdf_pages)
            if not pil_pages:
                return ImageExtractionResult(
                    path=path,
                    summary="",
                    model=model,
                    elapsed_sec=time.perf_counter() - start,
                    error="PDF contains no renderable pages",
                )
            pages_rendered = len(pil_pages)
            width, height = pil_pages[0].size
            encoded_images = [_image_to_base64_jpeg(p, max_dim=max_dim) for p in pil_pages]
        elif suffix in IMAGE_EXTENSIONS:
            with Image.open(path) as img:
                exif_date = extract_exif_date(img)
                width, height = img.size
                encoded_images = [_image_to_base64_jpeg(img, max_dim=max_dim)]
        else:
            return ImageExtractionResult(
                path=path,
                summary="",
                model=model,
                elapsed_sec=time.perf_counter() - start,
                error=f"Unsupported visual file extension: {suffix}",
            )

        summary = _call_ollama_vision(
            encoded_images,
            prompt=prompt,
            model=model,
            timeout=timeout,
        )
        return ImageExtractionResult(
            path=path,
            summary=summary,
            model=model,
            elapsed_sec=time.perf_counter() - start,
            exif_date=exif_date,
            width=width,
            height=height,
            pages_rendered=pages_rendered,
        )

    except urllib.error.URLError as exc:
        return ImageExtractionResult(
            path=path,
            summary="",
            model=model,
            elapsed_sec=time.perf_counter() - start,
            exif_date=exif_date,
            width=width,
            height=height,
            pages_rendered=pages_rendered,
            error=f"Could not reach local Ollama at {OLLAMA_CHAT_URL}: {exc}",
        )
    except Exception as exc:
        return ImageExtractionResult(
            path=path,
            summary="",
            model=model,
            elapsed_sec=time.perf_counter() - start,
            exif_date=exif_date,
            width=width,
            height=height,
            pages_rendered=pages_rendered,
            error=f"Vision extraction failed: {exc}",
        )


LOGO_HEADER_PROMPT = (
    "Look ONLY at the company, brand, bank, or university logo/letterhead in this document header. "
    "Reply with ONLY the short organization name (1-3 words, e.g. 'Slice', 'Inductis', 'PwC', 'IIMA', 'HDFC Bank'). "
    "If no company/organization logo or name is visible, reply ONLY 'Unknown'. No extra words."
)


def extract_pdf_header_vendor(
    pdf_path: str | Path,
    *,
    model: str = DEFAULT_VISION_MODEL,
    header_fraction: float = 0.32,
    timeout: int = 60,
) -> Optional[str]:
    """Render the top banner of PDF page 1 and read the company/institution logo via local VLM."""
    path = Path(pdf_path)
    if not path.exists() or path.suffix.lower() != ".pdf":
        return None
    try:
        pages = _render_pdf_pages(path, max_pages=1, dpi=150)
        if not pages:
            return None
        page = pages[0]
        w, h = page.size
        crop_h = max(120, int(h * header_fraction))
        banner = page.crop((0, 0, w, min(h, crop_h)))
        encoded = _image_to_base64_jpeg(banner, max_dim=336)

        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": LOGO_HEADER_PROMPT,
                        "images": [encoded],
                    }
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_ctx": 512, "num_predict": 20},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            OLLAMA_CHAT_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        reply = str((data.get("message") or {}).get("content", "")).strip()
        first_line = reply.splitlines()[0].strip().strip(".\"'`*") if reply else ""
        if not first_line or first_line.lower() in {"unknown", "none", "n/a", "na", "no logo"}:
            return None
        return first_line[:40]
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read an image or scanned PDF offline using local Ollama VLM."
    )
    parser.add_argument("file_path", help="Path to image (.png/.jpg/.heic/...) or scanned .pdf")
    parser.add_argument("--model", default=DEFAULT_VISION_MODEL, help="Ollama vision model name")
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PDF_PAGES, help="Max PDF pages to render")
    args = parser.parse_args()

    result = extract_image_details(args.file_path, model=args.model, max_pdf_pages=args.max_pages)
    print(f"File:          {result.path.name}")
    print(f"Model:         {result.model}")
    print(f"Time:          {result.elapsed_sec:.2f} s")
    print(f"Dimensions:    {result.width}x{result.height}")
    if result.pages_rendered:
        print(f"PDF Pages:     {result.pages_rendered}")
    print(f"EXIF Date:     {result.exif_date or 'N/A'}")
    if result.error:
        print(f"Error:         {result.error}")
        return 1
    print("\n--- Offline VLM Summary ---")
    print(result.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
