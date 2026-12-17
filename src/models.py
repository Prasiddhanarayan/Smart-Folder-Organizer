"""Strict Pydantic schemas for hybrid LLM-first file classification and safe filename hygiene.

Design:
- Reasoning-first JSON schema (`summary` BEFORE `category` and `proposed_name`) so the local
  LLM genuinely understands each file before deciding where it goes and what to name it.
- Personal context (`user_context.yaml`) provides owner details and brand aliases
  (Inductis -> EXL, Quadrillion Finance -> Slice, PricewaterhouseCoopers -> PwC).
- Python enforces deterministic safety: valid folders, <75% -> Needs_Review (original name
  preserved), illegal path char stripping, duplicate date cleanup, and word-boundary caps.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USER_CONTEXT_PATH = _PROJECT_ROOT / "user_context.yaml"

_DATE_RE = re.compile(r"^(?:0000-00-00|(?:19|20)\d{2}(?:-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?)?)$")
_ILLEGAL_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_GENERIC_CAMERA_STEM_RE = re.compile(
    r"^(?:img|dsc|pxl|vid|mov|mvi|dcim|photo|video|recording|audio|whatsapp[_ -]?(?:image|video|audio))[_ -]?\d+$",
    flags=re.IGNORECASE,
)
_SCANNER_PREFIX_RE = re.compile(
    r"^(?:adobe_?scan|camscanner|scanned_?doc(?:ument)?|gmail)(?:_+|$)",
    flags=re.IGNORECASE,
)
_GENERIC_VENDORS = {
    "unknown",
    "local",
    "personal",
    "none",
    "na",
    "n_a",
    "other",
    "document",
    "company",
    "employer",
    "adobe",
    "adobe_scan",
    "camscanner",
    "scanner",
    "scan",
    "screenshot",
    "gmail",
}
_CORP_SUFFIX_RE = re.compile(
    r"(?:_+(?:private|pvt|limited|ltd|incorporated|inc|llp|llc|corp|corporation|india))+$",
    flags=re.IGNORECASE,
)


def load_user_context(context_path: str | Path = DEFAULT_USER_CONTEXT_PATH) -> dict[str, Any]:
    """Load personal context profile (user_context.yaml) if present; returns {} if absent."""
    path = Path(context_path)
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:
        return {}


def sanitize_token(raw: str, *, max_len: int = 60, fallback: str = "Document") -> str:
    """Turn a free-form label into a clean filesystem-safe underscore token."""
    cleaned = _ILLEGAL_FILENAME_CHARS_RE.sub(" ", str(raw or "").strip())
    cleaned = cleaned.replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return fallback
    return cleaned[:max_len].rstrip("_") or fallback


def sanitize_vendor_prefix(vendor: Optional[str], *, max_len: int = 24) -> Optional[str]:
    """Normalize a short organization/company token (returns None if generic/unknown)."""
    if not vendor:
        return None
    token = sanitize_token(vendor, max_len=40, fallback="")
    if not token or token.lower() in _GENERIC_VENDORS:
        return None
    short = _CORP_SUFFIX_RE.sub("", token).strip("_")
    if not short or short.lower() in _GENERIC_VENDORS:
        return None
    return short[:max_len].rstrip("_") or None


def resolve_org_alias(
    raw_vendor: Optional[str],
    user_context: Optional[dict[str, Any]] = None,
    *,
    fallback_text: str = "",
) -> Optional[str]:
    """Map verbose/legal org names (e.g., 'Quadrillion Finance' -> 'Slice') via user_context.yaml."""
    ctx = user_context or {}
    aliases_cfg = ctx.get("organization_aliases") or {}

    def _match(text: str) -> Optional[str]:
        if not text:
            return None
        low = text.lower().replace("_", " ")
        candidates: list[tuple[int, str, str]] = []
        for canonical, variants in aliases_cfg.items():
            for v in variants or []:
                vc = str(v).strip().lower().replace("_", " ")
                if vc:
                    candidates.append((len(vc), vc, str(canonical)))
        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, needle, canonical in candidates:
            if re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", low):
                return canonical
        return None

    if raw_vendor:
        hit = _match(str(raw_vendor))
        if hit:
            return hit
    cleaned = sanitize_vendor_prefix(raw_vendor)
    if cleaned is None and fallback_text:
        hit = _match(fallback_text[:1200])
        if hit:
            return hit
    return cleaned


def normalize_date_str(raw: Optional[str], fallback: str = "0000-00-00") -> str:
    """Validate/normalize a date string into YYYY-MM-DD, YYYY-MM, YYYY, or fallback."""
    if not raw:
        return fallback
    val = str(raw).strip()
    if _DATE_RE.match(val):
        return val
    m = re.search(r"(19\d{2}|20\d{2})[-/_](\d{2})[-/_](\d{2})", val)
    if m:
        candidate = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if _DATE_RE.match(candidate):
            return candidate
    m = re.search(r"(19\d{2}|20\d{2})[-/_](\d{2})", val)
    if m:
        candidate = f"{m.group(1)}-{m.group(2)}"
        if _DATE_RE.match(candidate):
            return candidate
    m = re.search(r"\b(19\d{2}|20\d{2})\b", val)
    if m:
        return m.group(1)
    return fallback


def is_generic_media_stem(stem: str) -> bool:
    """Return True for generic camera/recorder filenames like IMG_4821 or MOV_0012."""
    return bool(_GENERIC_CAMERA_STEM_RE.match(stem.strip()))


def _truncate_at_word_boundary(token: str, max_len: int) -> str:
    if len(token) <= max_len:
        return token
    words = [w for w in token.split("_") if w]
    kept: list[str] = []
    curr = 0
    for w in words:
        add = len(w) + (1 if kept else 0)
        if curr + add > max_len:
            break
        kept.append(w)
        curr += add
    return "_".join(kept) if kept else token[:max_len].rstrip("_")


def sanitize_image_name(raw: str, *, max_words: int = 4, fallback: str = "Visual_Image") -> str:
    """Enforce a vivid, concise descriptive image name (2 to max_words words, default 4)."""
    token = sanitize_token(raw, max_len=60, fallback=fallback)
    # Strip trailing echoed image extensions
    token = re.sub(r"(?:_+(?:png|jpg|jpeg|webp|heic|gif))+$", "", token, flags=re.IGNORECASE)
    words = [w for w in token.split("_") if w and not w.isdigit()]
    if len(words) >= 2:
        chosen = words[:max_words]
        return "_".join(w if w.isupper() and len(w) <= 5 else w.capitalize() for w in chosen)
    if len(words) == 1:
        w = words[0]
        return f"{w if w.isupper() and len(w) <= 5 else w.capitalize()}_Image"
    return fallback


# Backwards-compatible alias
sanitize_two_word_name = sanitize_image_name


def sanitize_preserved_filename(raw: str, *, max_length: int = 100, fallback: str = "Unnamed_File") -> str:
    """Safely clean & truncate any raw filename (preserving extension) so Pydantic/OS never crash on long or odd names."""
    name = Path(str(raw or "")).name.strip()
    name = _ILLEGAL_FILENAME_CHARS_RE.sub("_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        return fallback
    p = Path(name)
    ext = p.suffix if (p.suffix and len(p.suffix) <= 12) else ""
    stem = name[: len(name) - len(ext)] if ext else name
    stem = stem.strip(" ._") or fallback
    max_stem = max(8, max_length - len(ext))
    if len(stem) > max_stem:
        stem = _truncate_at_word_boundary(stem, max_stem).rstrip(" ._") or stem[:max_stem].rstrip(" ._") or fallback
    return f"{stem}{ext}"


def build_clean_filename(
    *,
    doc_name: str,
    date_str: str,
    extension: str,
    is_image_category: bool = False,
    vendor: Optional[str] = None,
    category: Optional[str] = None,
    user_context: Optional[dict[str, Any]] = None,
    date_from_mtime: bool = False,
    max_length: int = 60,
) -> str:
    """Sanitize the LLM's natural proposed filename safely without overriding its subjective call."""
    del category
    ext = extension if extension.startswith(".") else f".{extension}" if extension else ""
    ext = ext.lower()
    safe_date = normalize_date_str(date_str)

    if is_image_category:
        base = sanitize_image_name(doc_name, max_words=4, fallback="Visual_Image")
        return f"{base}{ext}" if safe_date == "0000-00-00" else f"{base}_{safe_date}{ext}"

    stem = sanitize_token(doc_name, max_len=90, fallback="Document")
    ext_word = ext.lstrip(".")
    if ext_word:
        stem = re.sub(rf"(?:_+{re.escape(ext_word)})+$", "", stem, flags=re.IGNORECASE)
    stripped = _SCANNER_PREFIX_RE.sub("", stem).strip("_")
    if stripped and not stripped.isdigit():
        stem = stripped

    # Normalize legal/verbose org names inside the stem via user_context.yaml aliases
    if user_context:
        for canonical, variants in (user_context.get("organization_aliases") or {}).items():
            for variant in variants or []:
                v_tok = sanitize_token(str(variant), max_len=50, fallback="")
                if v_tok and v_tok.lower() != str(canonical).lower() and len(v_tok) >= 5:
                    stem = re.sub(
                        rf"(?i)(?<![A-Za-z0-9]){re.escape(v_tok)}(?![A-Za-z0-9])",
                        str(canonical),
                        stem,
                    )

    # First strip exact full date matches (YYYY-MM-DD / YYYY_MM_DD / YYYYMMDD) so day digits are never left dangling
    for dv in (safe_date, safe_date.replace("-", "_"), safe_date.replace("-", "")):
        if dv and dv != "0000-00-00" and dv != "00000000":
            stem = re.sub(rf"(?:^|_){re.escape(dv)}(?:_|$)", "_", stem).strip("_")

    # Then reconcile any remaining standalone doc year (e.g., 2017) vs later scan/mtime date
    embedded_years = re.findall(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", stem)
    if embedded_years:
        doc_year = embedded_years[0]
        if safe_date == "0000-00-00" or (date_from_mtime and not safe_date.startswith(doc_year)):
            safe_date = doc_year
        if safe_date.startswith(doc_year):
            stem = re.sub(rf"(?:^|_){doc_year}(?:_\d{{2}})?(?:_|$)", "_", stem).strip("_")

    # Optional vendor prepend only when supplied explicitly (e.g., PDF header logo or batch context)
    if vendor:
        v_clean = resolve_org_alias(vendor, user_context)
        if v_clean:
            v_first = v_clean.split("_")[0].lower()
            if not (stem.lower().startswith(v_clean.lower()) or (len(v_first) >= 3 and v_first in stem.lower())):
                stem = f"{v_clean}_{stem}"

    max_stem = max(20, max_length - (len(safe_date) + 1 if safe_date != "0000-00-00" else 0) - len(ext))
    stem = _truncate_at_word_boundary(re.sub(r"_+", "_", stem).strip("_") or "Document", max_stem)

    if safe_date == "0000-00-00":
        return f"{stem}{ext}"
    return f"{stem}_{safe_date}{ext}"


def extract_valid_folders(rules: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Flatten rules.yaml into a map of `folder_path -> metadata` for all allowed destinations."""
    folders: dict[str, dict[str, Any]] = {}
    categories = rules.get("categories") or {}

    for cat_key, cfg in categories.items():
        if not isinstance(cfg, dict):
            continue
        subcats = cfg.get("subcategories")
        if isinstance(subcats, dict) and subcats:
            for sub_key, sub_cfg in subcats.items():
                if not isinstance(sub_cfg, dict):
                    continue
                folder = str(sub_cfg.get("folder", f"{cat_key}/{sub_key}"))
                folders[folder] = {
                    "category_key": cat_key,
                    "subcategory_key": sub_key,
                    "type": cfg.get("type", "document"),
                    "retention": cfg.get("retention", "short_term"),
                    "routing": cfg.get("routing", "ai"),
                    "description": sub_cfg.get("description", ""),
                }
        else:
            folder = str(cfg.get("folder", cat_key))
            folders[folder] = {
                "category_key": cat_key,
                "subcategory_key": None,
                "type": cfg.get("type", "document"),
                "retention": cfg.get("retention", "short_term"),
                "routing": cfg.get("routing", "ai"),
                "description": cfg.get("description", ""),
            }

    review_folder = str((rules.get("paths") or {}).get("review_folder", "Needs_Review"))
    folders[review_folder] = {
        "category_key": "Needs_Review",
        "subcategory_key": None,
        "type": "review",
        "retention": "review",
        "routing": "fallback",
        "description": "Uncertain, blurry, encrypted, or unreadable files requiring human review.",
    }
    return folders


class LLMClassificationOutput(BaseModel):
    """Reasoning-first schema passed directly to Ollama's `format` parameter.

    `summary` comes FIRST so the model reasons about what the file truly is before
    selecting `category` and writing `proposed_name`.
    """

    summary: str = Field(
        ...,
        min_length=5,
        max_length=160,
        description="1 short sentence: what this file is, who issued it, and its real date.",
    )
    category: str = Field(
        ...,
        description="Best matching folder path chosen subjectively from the allowed folders list.",
    )
    vendor: str = Field(
        default="Unknown",
        max_length=30,
        description="Short brand/company/institution name if relevant (e.g., EXL, Slice, PwC, IIMA, IIMB, IIT_Roorkee, SBI), else 'Unknown'.",
    )
    date_str: str = Field(
        default="0000-00-00",
        max_length=12,
        description="True event/document/photo date in YYYY-MM-DD, YYYY-MM, or YYYY format (ignore scanner dates); '0000-00-00' if none.",
    )
    proposed_name: str = Field(
        ...,
        min_length=3,
        max_length=48,
        description=(
            "Short filename (NO date, NO extension). "
            "Personal exams/degrees/IDs: e.g. 'Prasiddha_CAT_Scorecard', 'Prasiddha_JEE_Advanced_Admit_Card', 'Prasiddha_IIT_Roorkee_Degree', 'Prasiddha_PAN_Card'. "
            "Company/college/receipts: e.g. 'Slice_Employment_Agreement', 'EXL_Relieving_Letter', 'EXL_Payslip', 'PwC_Internship_Offer', 'IIMA_Admission_Offer', 'IIMA_Fee_Receipt'. "
            "Images/*: vivid 3-4 word description (max 4 words) of who/what is in the image and the setting, e.g. 'Prasiddha_Apurva_Video_Call', 'Golden_Hour_Beach_Sunset', 'Apurva_Smiling_Cafe_Portrait'."
        ),
    )
    confidence: int = Field(
        ...,
        ge=0,
        le=100,
        description="Honest integer confidence percentage from 0 to 100 (e.g. 95 when sure, 50 when uncertain).",
    )
    has_unknown_face: bool = Field(
        default=False,
        description=(
            "True ONLY for non-document photos (Images/*) clearly showing at least one human face who is NOT "
            "recognized among the provided reference faces. False for documents, IDs, receipts, screenshots without "
            "faces, landscapes, objects, or when every visible person is recognized."
        ),
    )
    detected_people: list[str] = Field(
        default_factory=list,
        description=(
            "Names of recognized known people visible in this photo (strictly matching the reference face labels "
            "provided, e.g. ['Prasiddha'] or ['Prasiddha', 'Apurva']); empty list if none or not a personal photo."
        ),
    )

    @field_validator("summary", mode="before")
    @classmethod
    def _clamp_summary(cls, value: Any) -> str:
        s = str(value or "File summary unavailable.").strip()
        if len(s) < 5:
            s = f"{s} file".strip().ljust(5, ".")
        return s[:160]

    @field_validator("vendor", mode="before")
    @classmethod
    def _clamp_vendor(cls, value: Any) -> str:
        s = str(value or "Unknown").strip()
        return (s[:30] or "Unknown")

    @field_validator("date_str", mode="before")
    @classmethod
    def _clamp_date(cls, value: Any) -> str:
        return normalize_date_str(value)[:12]

    @field_validator("proposed_name", mode="before")
    @classmethod
    def _clamp_proposed_name(cls, value: Any) -> str:
        s = str(value or "Document").strip()
        if len(s) < 3:
            s = "Document"
        return s[:48]

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: Any) -> int:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 0
        if 0.0 < num <= 1.0:
            num *= 100.0
        return max(0, min(100, int(round(num))))


class BatchClassificationItem(LLMClassificationOutput):
    """Single item inside a multi-file Gemini batch response, keyed by `file_index`."""

    file_index: int = Field(
        ...,
        ge=0,
        description="Exact integer index of the file from the input list (0, 1, 2, ...).",
    )


class BatchClassificationOutput(BaseModel):
    """Structured batch response returning one classification per input file_index."""

    items: list[BatchClassificationItem] = Field(
        ...,
        description="One classification entry for every input file_index provided in the prompt.",
    )


class FileClassification(BaseModel):
    """Validated, filesystem-ready classification record used by classifier, organizer, watcher, and UI."""

    date_str: str = Field(default="0000-00-00")
    vendor: str = Field(default="Unknown")
    category: str = Field(...)
    clean_filename: str = Field(...)
    confidence: int = Field(..., ge=0, le=100)
    reason: str = Field(..., min_length=3, max_length=300)
    needs_review: bool = Field(default=False)
    routing_method: Literal["ai_text", "ai_vision", "deterministic", "fallback"] = Field(default="ai_text")
    has_unknown_face: bool = Field(default=False)
    detected_people: list[str] = Field(default_factory=list)

    @field_validator("date_str", mode="before")
    @classmethod
    def _validate_date(cls, value: Any) -> str:
        return normalize_date_str(value)

    @field_validator("vendor", mode="before")
    @classmethod
    def _validate_vendor(cls, value: Any) -> str:
        return sanitize_token(str(value or ""), max_len=40, fallback="Unknown")

    @field_validator("category")
    @classmethod
    def _validate_category_nonempty(cls, value: str) -> str:
        cleaned = value.strip().strip("/")
        if not cleaned or ".." in cleaned:
            raise ValueError(f"Invalid category folder path: {value!r}")
        return cleaned

    @field_validator("reason", mode="before")
    @classmethod
    def _clamp_reason(cls, value: Any) -> str:
        s = str(value or "Classified automatically.").strip()
        if len(s) < 3:
            s = "Classified."
        return s[:300]

    @field_validator("clean_filename", mode="before")
    @classmethod
    def _validate_filename_safe(cls, value: Any) -> str:
        return sanitize_preserved_filename(str(value or ""), max_length=100)

    def apply_rules_guardrails(
        self,
        *,
        valid_folders: dict[str, dict[str, Any]],
        confidence_threshold: int = 75,
        review_folder: str = "Needs_Review",
        original_filename: Optional[str] = None,
    ) -> "FileClassification":
        """Safety net: ensure valid folder and route <threshold confidence to Needs_Review."""
        preserved_name = (
            sanitize_preserved_filename(original_filename, max_length=100)
            if original_filename
            else self.clean_filename
        )

        if self.category not in valid_folders:
            return self.model_copy(
                update={
                    "category": review_folder,
                    "clean_filename": preserved_name,
                    "needs_review": True,
                    "routing_method": "fallback",
                    "reason": f"Unrecognized category '{self.category}'; routed to {review_folder}. ({self.reason})"[:300],
                }
            )
        if self.category == review_folder:
            return self.model_copy(
                update={
                    "clean_filename": preserved_name,
                    "needs_review": True,
                }
            )
        if self.confidence < confidence_threshold and self.routing_method != "deterministic":
            return self.model_copy(
                update={
                    "category": review_folder,
                    "clean_filename": preserved_name,
                    "needs_review": True,
                    "reason": f"Confidence {self.confidence}% < {confidence_threshold}% (suggested: {self.category}). {self.reason}"[:300],
                }
            )
        return self
