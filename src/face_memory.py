"""Local face-memory store (`reference_faces/<PersonName>/`) for multimodal person recognition.

Stores compact, gitignored JPEG reference thumbnails per person so Gemini Flash can
recognize known faces directly during photo classification and ask the user in localhost
whenever a new unrecognized face appears.
"""

from __future__ import annotations

import io
import re
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE_FACES_DIR = _PROJECT_ROOT / "reference_faces"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def sanitize_person_name(raw: str) -> str:
    """Clean a user-entered person name into a safe folder/display label (e.g. 'Apurva', 'Mom')."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", str(raw or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    if not cleaned:
        return ""
    return " ".join(w if w.isupper() and len(w) <= 4 else w.capitalize() for w in cleaned.split(" "))[:36]


def parse_people_input(raw: str) -> list[str]:
    """Parse comma/ampersand-separated names into deduplicated clean person names."""
    parts = re.split(r"[,&+]+|\band\b", str(raw or ""), flags=re.IGNORECASE)
    seen: set[str] = set()
    names: list[str] = []
    for p in parts:
        clean = sanitize_person_name(p)
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            names.append(clean)
    return names


def list_known_people(ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR) -> dict[str, list[Path]]:
    """Return `{person_name: [image_paths...]}` sorted by person name."""
    root = Path(ref_dir)
    if not root.exists() or not root.is_dir():
        return {}
    people: dict[str, list[Path]] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        imgs = sorted(
            [
                f
                for f in entry.iterdir()
                if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in IMAGE_EXTS
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if imgs:
            people[entry.name] = imgs
    return people


_REF_FACE_CACHE: dict[tuple[str, int, int, tuple[tuple[str, float], ...]], list[tuple[str, bytes]]] = {}


def load_reference_faces(
    ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR,
    *,
    max_people: int = 8,
    max_dim: int = 320,
) -> list[tuple[str, bytes]]:
    """Load 1 compact JPEG reference image per known person for multimodal matching (mtime-cached)."""
    known = list_known_people(ref_dir)
    sig_items: list[tuple[str, float]] = []
    for person_name, img_paths in list(known.items())[:max_people]:
        try:
            sig_items.append((str(img_paths[0]), img_paths[0].stat().st_mtime))
        except OSError:
            continue
    cache_key = (str(Path(ref_dir).resolve()), max_people, max_dim, tuple(sig_items))
    if cache_key in _REF_FACE_CACHE:
        return _REF_FACE_CACHE[cache_key]

    loaded: list[tuple[str, bytes]] = []
    for person_name, img_paths in list(known.items())[:max_people]:
        for img_path in img_paths:
            try:
                with Image.open(img_path) as raw:
                    im = ImageOps.exif_transpose(raw).convert("RGB")
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=76, optimize=True)
                loaded.append((person_name, buf.getvalue()))
                break
            except Exception:
                continue
    if len(_REF_FACE_CACHE) > 8:
        _REF_FACE_CACHE.clear()
    _REF_FACE_CACHE[cache_key] = loaded
    return loaded


def save_reference_face(
    person_name: str,
    source_image: Path | bytes,
    *,
    ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR,
    max_dim: int = 640,
) -> Path:
    """Save a compact local JPEG reference thumbnail for `person_name` inside `reference_faces/`."""
    clean_name = sanitize_person_name(person_name)
    if not clean_name:
        raise ValueError("Person name cannot be empty.")

    person_dir = Path(ref_dir) / clean_name
    person_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(source_image, (bytes, bytearray)):
        with Image.open(io.BytesIO(source_image)) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        stem = "ref"
    else:
        src_path = Path(source_image)
        with Image.open(src_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        stem = re.sub(r"[^A-Za-z0-9]+", "_", src_path.stem).strip("_")[:24] or "ref"

    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    ts = time.strftime("%Y%m%d_%H%M%S")
    dest = person_dir / f"{ts}_{stem}.jpg"
    im.save(dest, format="JPEG", quality=85, optimize=True)
    return dest


def delete_reference_person(
    person_name: str,
    *,
    ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR,
) -> bool:
    """Remove all saved reference thumbnails for `person_name`."""
    clean_name = sanitize_person_name(person_name)
    if not clean_name:
        return False
    root = Path(ref_dir).resolve()
    target = (root / clean_name).resolve()
    if target.parent != root or not target.exists():
        return False
    shutil.rmtree(target)
    return True


def resolve_folder_for_people(
    people_names: list[str],
    valid_folders: dict[str, dict[str, Any]],
    *,
    owner_name: str = "Prasiddha",
    use_friends_folder_for_new: bool = False,
) -> str:
    """Pick the cleanest `Images/...` destination folder for the identified people."""
    clean = [sanitize_person_name(n) for n in people_names if sanitize_person_name(n)]
    if not clean:
        return "Images/Others"

    low_set = {n.lower() for n in clean}
    owner_low = owner_name.strip().lower()

    # Exact matches against existing configured Image folders (e.g. Prasiddha, Apurva, Prasiddha & Apurva)
    if len(clean) == 1:
        only = clean[0]
        candidate = f"Images/{only}'s Images"
        for existing in valid_folders:
            if existing.lower() == candidate.lower():
                return existing
        if use_friends_folder_for_new and "Images/Prasiddha's Friends Images" in valid_folders:
            return "Images/Prasiddha's Friends Images"
        return candidate

    if len(clean) == 2:
        # Check for configured couple/pair folder like "Images/Prasiddha & Apurva"
        for existing in valid_folders:
            if not existing.startswith("Images/") or "&" not in existing:
                continue
            existing_low = existing.lower()
            if all(n.lower() in existing_low for n in clean):
                return existing

    # Group photo or owner + others
    if owner_low in low_set or use_friends_folder_for_new:
        for existing in valid_folders:
            if existing.startswith("Images/") and "friends" in existing.lower():
                return existing

    if len(clean) == 2:
        return f"Images/{clean[0]} & {clean[1]}"
    return "Images/Prasiddha's Friends Images" if "Images/Prasiddha's Friends Images" in valid_folders else "Images/Others"
