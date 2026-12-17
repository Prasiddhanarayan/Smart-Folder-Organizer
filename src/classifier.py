"""Dual-backend file classifier: Gemini Flash (Fast Multimodal) + Local Ollama (100% Offline).

Architecture ("Best of Both Worlds"):
1. Backend Switcher (`backend="gemini" | "ollama"`):
   - `gemini`: Uses Gemini Flash (`gemini-3.5-flash-lite`) with native multimodal vision
     (sends text + compact page-1 visual for PDFs and direct image bytes for photos/screenshots)
     in ONE ~1-2s structured JSON call.
   - `ollama`: 100% offline local Ollama (`qwen2.5:3b` + `qwen2.5vl:3b`) with zero cloud calls.
2. Reasoning-First LLM Schema (`summary` BEFORE `category` and `proposed_name`) grounded in
   your `rules.yaml` and personal `user_context.yaml`.
3. Lightweight Post-LLM Policy Guardrails + `<75%` Confidence -> `Needs_Review/` safety net.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from PIL import Image, ImageOps
import pypdfium2 as pdfium

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Load .env cleanly if present
load_dotenv(_PROJECT_ROOT / ".env")

from src.extract_image import IMAGE_EXTENSIONS, extract_pdf_header_vendor
from src.face_memory import DEFAULT_REFERENCE_FACES_DIR, load_reference_faces
from src.models import (
    BatchClassificationOutput,
    DEFAULT_USER_CONTEXT_PATH,
    FileClassification,
    LLMClassificationOutput,
    build_clean_filename,
    extract_valid_folders,
    is_generic_media_stem,
    load_user_context,
    normalize_date_str,
    resolve_org_alias,
    sanitize_token,
    sanitize_vendor_prefix,
)
from src.reader import DEFAULT_RULES_PATH, FileReadResult, load_rules, read_file

BackendType = Literal["gemini", "ollama"]

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEXT_MODEL = DEFAULT_OLLAMA_MODEL  # Backwards-compatible alias
DEFAULT_BACKEND: BackendType = "gemini" if os.environ.get("GEMINI_API_KEY") else "ollama"
DEFAULT_TIMEOUT_SEC = 90
MAX_PROMPT_CONTENT_CHARS = 3500

_MEANINGLESS_FILENAME_RE = re.compile(
    r"^(?:adobe\s*scan|camscanner|scan|screenshot|img|dsc|pxl|document|doc|file|whatsapp|\d[\d\s_()\-]*)$",
    flags=re.IGNORECASE,
)

_GEMINI_CLIENT: Any = None
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
)
_EXHAUSTED_DAILY_MODELS: set[str] = set()


def is_gemini_configured() -> bool:
    """Return True if GEMINI_API_KEY is available in environment or project .env."""
    load_dotenv(_PROJECT_ROOT / ".env")
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _get_gemini_client() -> Any:
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        from google import genai
        from google.genai import types

        load_dotenv(_PROJECT_ROOT / ".env")
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment or smart-folder-organizer/.env")
        # Disable SDK's hidden tenacity retry loop so daily-quota 429s fail over immediately instead of stalling
        _GEMINI_CLIENT = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=45000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _GEMINI_CLIENT


def _is_daily_quota_error(err_str: str) -> bool:
    """Return True when Gemini reports daily RPD exhaustion (retrying in seconds cannot recover)."""
    low = err_str.lower()
    if "per day" in low or "requestsperday" in low or "perday" in low:
        return True
    m_sec = re.search(r"retrydelay['\"]?\s*:\s*['\"]?(\d+)", low)
    if m_sec and int(m_sec.group(1)) > 120:
        return True
    if re.search(r"retry\s+in\s+\d+h", low):
        return True
    return False


def _generate_gemini_json(
    *,
    contents: list[Any],
    system_instruction: str,
    response_schema: Any,
    preferred_model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Call Gemini with instant daily-quota failover across fast Flash models and bounded RPM backoff."""
    from google.genai import types

    client = _get_gemini_client()
    candidates: list[str] = []
    for m in (preferred_model, *GEMINI_FALLBACK_MODELS):
        if m and m not in candidates and m not in _EXHAUSTED_DAILY_MODELS:
            candidates.append(m)
    if not candidates:
        candidates = [preferred_model]

    last_err: Optional[Exception] = None
    backoff_schedule = (3.0, 8.0, 15.0)

    for active_m in candidates:
        for attempt in range(len(backoff_schedule) + 1):
            try:
                response = client.models.generate_content(
                    model=active_m,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=0.1,
                    ),
                )
                return (response.text or "").strip()
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                err_low = err_str.lower()
                if _is_daily_quota_error(err_str):
                    _EXHAUSTED_DAILY_MODELS.add(active_m)
                    break  # Fail over immediately to the next Gemini model (0s wasted!)
                if "404" in err_low or "not_found" in err_low:
                    _EXHAUSTED_DAILY_MODELS.add(active_m)
                    break
                is_transient = any(
                    k in err_low for k in ("429", "resource_exhausted", "rate", "503", "unavailable", "504", "deadline")
                )
                if is_transient and attempt < len(backoff_schedule):
                    m_delay = re.search(r"retry\s*(?:in|delay)[^\d]*(\d+(?:\.\d+)?)", err_low)
                    wait_sec = float(m_delay.group(1)) + 1.0 if m_delay else backoff_schedule[attempt]
                    if wait_sec > 60.0:
                        _EXHAUSTED_DAILY_MODELS.add(active_m)
                        break
                    time.sleep(min(25.0, max(2.0, wait_sec)))
                    continue
                break
    raise last_err or RuntimeError("Gemini classification failed across all fallback models")


def _render_compact_jpeg(path: Path, *, max_dim: int = 640) -> Optional[bytes]:
    """Encode an image file or scanned PDF page 1 as compact RGB JPEG bytes for fast multimodal Gemini calls."""
    if not path.exists() or not path.is_file():
        return None
    suffix = path.suffix.lower()
    try:
        pil_img: Optional[Image.Image] = None
        if suffix in IMAGE_EXTENSIONS:
            with Image.open(path) as raw:
                pil_img = ImageOps.exif_transpose(raw).convert("RGB")
        elif suffix == ".pdf":
            doc = pdfium.PdfDocument(str(path))
            try:
                if len(doc) > 0:
                    page = doc[0]
                    try:
                        pil_img = page.render(scale=96 / 72.0).to_pil().convert("RGB")
                    finally:
                        page.close()
            finally:
                doc.close()

        if pil_img is None:
            return None
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=76, optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def _get_ai_folders(
    valid_folders: dict[str, dict[str, Any]], *, allow_image_folders: bool = True
) -> dict[str, dict[str, Any]]:
    """Return AI-routed destination folders (non-image files cannot pick Images/*)."""
    return {
        folder: meta
        for folder, meta in valid_folders.items()
        if meta.get("routing") != "by_extension"
        and (allow_image_folders or not folder.startswith("Images/"))
    }


def _build_ollama_schema(allowed_folders: list[str]) -> dict[str, Any]:
    """Export reasoning-first JSON schema with strict enum constraint on category."""
    schema = copy.deepcopy(LLMClassificationOutput.model_json_schema())
    if "properties" in schema and "category" in schema["properties"]:
        schema["properties"]["category"]["enum"] = allowed_folders
    return schema


def _filename_hint_for_prompt(filename: str) -> str:
    """Hide scanner/cryptic filenames (Adobe Scan, Screenshot, 23167829) so the LLM reads content."""
    stem = Path(filename).stem.strip()
    lower = stem.lower()
    if (
        lower.startswith(("adobe scan", "screenshot", "camscanner", "img_", "dsc_", "pxl_", "whatsapp"))
        or _MEANINGLESS_FILENAME_RE.match(stem)
        or sum(ch.isalpha() for ch in stem) < 3
    ):
        return "(hidden — generic scanner or numeric filename; judge 100% from content)"
    return filename


def _format_user_context_block(user_context: dict[str, Any]) -> str:
    """Format user_context.yaml into a concise personal bio for the LLM."""
    if not user_context:
        return ""
    owner = user_context.get("owner") or {}
    edu = user_context.get("education") or {}
    aliases = user_context.get("organization_aliases") or {}

    lines = ["ABOUT THE USER (use this context accurately — NEVER invent or mix organizations across unrelated files):"]
    if owner.get("first_name"):
        lines.append(f"- Owner: {owner.get('full_name') or owner.get('first_name')} (first name: {owner.get('first_name')})")
    school = edu.get("school") or {}
    ug = edu.get("undergrad") or {}
    mba = edu.get("mba") or {}
    if school.get("exams"):
        lines.append(f"- School ({school.get('graduation_year', '')}): {', '.join(school['exams'])}")
    if ug.get("institution"):
        ug_exams = ", ".join(ug.get("entrance_exams") or [])
        ug_extra = f"; entrance exams: {ug_exams}" if ug_exams else ""
        lines.append(f"- Undergrad: {ug.get('institution')} (graduated {ug.get('graduation_year', '')}{ug_extra})")
    if mba.get("institution"):
        other = ", ".join(mba.get("other_offers") or [])
        extra = f"; other MBA offers: {other}" if other else ""
        lines.append(f"- MBA: {mba.get('institution')} ({mba.get('program', '')}; entrance exam: {mba.get('entrance_exam', '')}{extra})")
    if aliases:
        pairs = [f"{', '.join(v[:2])} -> {k}" for k, v in aliases.items() if v]
        lines.append("- Legal entity to short brand aliases (apply ONLY when that entity actually appears in THIS file): " + "; ".join(pairs))
    return "\n".join(lines) + "\n\n"


def _build_classification_prompt(
    read_res: FileReadResult,
    rules: dict[str, Any],
    ai_folders: dict[str, dict[str, Any]],
    user_context: Optional[dict[str, Any]] = None,
    known_face_names: Optional[list[str]] = None,
) -> tuple[str, str]:
    """Build a clean, high-signal prompt for subjective categorization & natural naming."""
    owner_first = ((user_context or {}).get("owner") or {}).get("first_name", "Owner")

    folder_lines = []
    for folder, meta in ai_folders.items():
        retention = meta.get("retention", "")
        tag = f" ({retention})" if retention else ""
        desc = meta.get("description", "").strip()
        folder_lines.append(f'- "{folder}"{tag}: {desc}')

    priority_rules = (rules.get("classification") or {}).get("priority_rules") or []
    principles = "\n".join(f"- {r}" for r in priority_rules)
    ctx_block = _format_user_context_block(user_context or {})

    face_block = ""
    if read_res.is_image:
        if known_face_names:
            known_csv = ", ".join(known_face_names)
            face_block = (
                "\n\nFACE RECOGNITION FOR PERSONAL PHOTOS (Images/* ONLY — ignore for documents/IDs/receipts):\n"
                f"- Labeled reference face photos are attached for: {known_csv}.\n"
                "- Compare any clearly visible human face in the TARGET IMAGE against those reference photos.\n"
                "- Put every matched known person's exact name into `detected_people` and use their name in the folder/filename.\n"
                "- Set `has_unknown_face: true` ONLY if the TARGET IMAGE is a personal photo (Images/*) showing at least one "
                "clearly visible human face who does NOT match any of the attached reference photos. "
                "Set `has_unknown_face: false` for documents, IDs, receipts, screenshots without people, landscapes/objects, "
                "or when every visible person is recognized."
            )
        else:
            face_block = (
                "\n\nFACE DETECTION FOR PERSONAL PHOTOS (Images/* ONLY — ignore for documents/IDs/receipts):\n"
                "- No reference face photos are saved yet.\n"
                "- If the TARGET IMAGE is a personal photo (Images/*) with at least one clearly visible human face, "
                "set `has_unknown_face: true` so the user can name who is in the photo in the app.\n"
                "- Set `has_unknown_face: false` for documents, IDs, receipts, screenshots without people, landscapes, or objects."
            )

    system_prompt = (
        "You are an intelligent personal document & photo organizer.\n"
        "Carefully inspect the content (and image/logo if attached) of THIS single file, understand what it truly is, "
        "choose the single best folder from AVAILABLE FOLDERS, and create a crisp, natural human filename.\n\n"
        + ctx_block
        + "AVAILABLE FOLDERS (choose strictly one exact folder string):\n"
        + "\n".join(folder_lines)
        + "\n\nGUIDING PRINCIPLES:\n"
        + principles
        + face_block
        + "\n\nHOW TO NAME FILES (keep names clean, short, specific, and immediately recognizable):\n"
        f"- Personal exams, marksheets, degrees, & IDs -> `{owner_first}_<WhatItIs>` "
        f"(e.g., `{owner_first}_CAT_Scorecard`, `{owner_first}_JEE_Advanced_Admit_Card`, `{owner_first}_JEE_Advanced_Rank_List`, "
        f"`{owner_first}_IIT_Roorkee_Degree`, `{owner_first}_IIMA_ID_Card`, `{owner_first}_PAN_Card`). "
        "Do NOT prefix exam organizing institutes like IIT_Delhi.\n"
        "- Company / employment / college offer / receipt / travel docs -> `<ShortBrand>_<WhatItIs>` "
        "(e.g., `EXL_Payslip`, `EXL_Settlement_Payslip`, `EXL_Relieving_Letter`, `Slice_Payslip`, `Slice_Employment_Agreement`, "
        "`PwC_Internship_Offer`, `IIMA_Admission_Offer`, `IIMA_Fee_Receipt`, `SBI_Education_Loan_Form`). "
        "Only use a company/brand that ACTUALLY appears in this file's text or logo!\n"
        "- Images/* (non-document photos/screenshots) -> vivid 3-4 word description (max 4 words) capturing WHO/WHAT is in the image + scene/action "
        "(e.g., `Prasiddha_Apurva_Video_Call`, `Apurva_Smiling_Cafe_Portrait`, `Golden_Hour_Beach_Sunset`, `WhatsApp_Trip_Plan_Chat`).\n"
        "- `date_str`: the TRUE event/exam/issue/photo date in YYYY-MM-DD, YYYY-MM, or YYYY format (e.g., '2017' for a 2017 JEE doc even if scanned in 2024!). "
        "Do NOT include the date or file extension inside `proposed_name`.\n"
        "- Output valid JSON matching the schema. First summarize accurately in `summary`, then choose `category` and `proposed_name`."
    )

    content_snippet = (read_res.text or "").strip()[:MAX_PROMPT_CONTENT_CHARS]
    is_scanner = read_res.path.name.lower().startswith(("adobe scan", "camscanner", "scan"))
    if is_scanner and read_res.date_source in {"mtime", "pdf_meta"}:
        date_hint_line = "Date Hint: (scanner timestamp hidden — read the real date/year from the document content or image)"
    else:
        date_hint_line = f"Date Hint ({read_res.date_source}): {read_res.date_hint}"

    content_block = (
        f"--- EXTRACTED TEXT ---\n{content_snippet}\n--- END TEXT ---"
        if content_snippet
        else "(No selectable text — inspect the attached image directly!)"
    )

    user_prompt = (
        f"Filename Hint: {_filename_hint_for_prompt(read_res.path.name)}\n"
        f"File Extension: {read_res.path.suffix.lower()} | Is Image File: {read_res.is_image}\n"
        f"Current Folder Hint: {read_res.parent_folder}\n"
        f"{date_hint_line}\n\n"
        f"{content_block}"
    )
    return system_prompt, user_prompt


def _call_gemini_classifier(
    system_prompt: str,
    user_prompt: str,
    allowed_folders: list[str],
    *,
    image_bytes: Optional[bytes] = None,
    reference_faces: Optional[list[tuple[str, bytes]]] = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> LLMClassificationOutput:
    """Call Gemini Flash API with native multimodal input + strict Pydantic JSON output."""
    from google.genai import types

    contents: list[Any] = [user_prompt]
    if reference_faces:
        contents.append("KNOWN REFERENCE FACES (use these ONLY to identify people in the target image):")
        for person_name, ref_bytes in reference_faces:
            contents.append(f"Reference photo of {person_name}:")
            contents.append(types.Part.from_bytes(data=ref_bytes, mime_type="image/jpeg"))
    if image_bytes:
        if reference_faces:
            contents.append("TARGET IMAGE TO CLASSIFY:")
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))

    # Add strict enum reminder to system instruction (Gemini schema honors Pydantic + system enum)
    strict_system = (
        system_prompt
        + "\n\nSTRICT CATEGORY ENUM (category MUST exactly equal one of these strings):\n"
        + json.dumps(allowed_folders)
    )
    raw = _generate_gemini_json(
        contents=contents,
        system_instruction=strict_system,
        response_schema=LLMClassificationOutput,
        preferred_model=model,
    )
    return LLMClassificationOutput.model_validate_json(raw)


def _call_ollama_classifier(
    system_prompt: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
    url: str = OLLAMA_CHAT_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> LLMClassificationOutput:
    """Call local Ollama /api/chat with reasoning-first schema-constrained JSON output."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": json_schema,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "repeat_penalty": 1.15,
                "num_ctx": 3072,
                "num_predict": 320,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw_content = str((data.get("message") or {}).get("content", "")).strip()
    return LLMClassificationOutput.model_validate_json(raw_content)


def _apply_policy_guardrails(
    category: str,
    llm_summary: str,
    read_res: FileReadResult,
    valid_folders: dict[str, dict[str, Any]],
) -> tuple[str, Optional[str]]:
    """Lightweight post-LLM policy guardrails (LLM decides first; guardrails only catch clear boundary violations)."""
    haystack = f"{read_res.path.name}\n{llm_summary}\n{(read_res.text or '')[:1500]}".lower()

    if (
        "Job Docs/Payslips" in valid_folders
        and any(s in haystack for s in ("payslip", "pay slip", "salary slip", "settlepayslip", "earnings and deductions"))
        and not any(b in haystack for b in ("payment receipt", "transaction confirmation", "offer letter"))
    ):
        if category != "Job Docs/Payslips":
            return "Job Docs/Payslips", "[Policy: Payslip -> Job Docs/Payslips]"
        return category, None

    if (
        "Mixed Receipts" in valid_folders
        and any(s in haystack for s in ("payment receipt", "transaction confirmation", "fee receipt", "payment status", "transaction id", "fee remittance"))
        and not any(b in haystack for b in ("offer of admission", "admission offer", "rank list", "seat allocation"))
    ):
        if category != "Mixed Receipts":
            return "Mixed Receipts", "[Policy: Receipt -> Mixed Receipts]"
        return category, None

    if (
        "Education Docs/MBA" in valid_folders
        and any(s in haystack for s in ("common admission test", "cat 2023", "cat scorecard", "admission offer", "offer of admission"))
        and any(org in haystack for org in ("iim", "pgp", "mba", "cat"))
    ):
        if category != "Education Docs/MBA":
            return "Education Docs/MBA", "[Policy: MBA/CAT/IIM -> Education Docs/MBA]"
        return category, None

    if (
        "Education Docs/Undergrad" in valid_folders
        and any(s in haystack for s in ("jee (main)", "jee main", "jee (adv", "jee(adv", "jee advanced", "joint entrance examination", "josaa", "rank list"))
    ):
        if category != "Education Docs/Undergrad":
            return "Education Docs/Undergrad", "[Policy: JEE/JoSAA -> Education Docs/Undergrad]"
        return category, None

    if (
        "Education Docs/Other" in valid_folders
        and any(s in haystack for s in ("scholar loan", "education loan", "loan to be applied"))
    ):
        if category != "Education Docs/Other":
            return "Education Docs/Other", "[Policy: Education Loan -> Education Docs/Other]"
        return category, None

    if (
        "Job Docs/Tax & EPFO" in valid_folders
        and any(s in haystack for s in ("epfo", "member passbook", "tax computation", "form 16", "itr acknowledgment"))
    ):
        if category != "Job Docs/Tax & EPFO":
            return "Job Docs/Tax & EPFO", "[Policy: EPFO/Tax -> Job Docs/Tax & EPFO]"
        return category, None

    if (
        "Job Docs/Offers & Letters" in valid_folders
        and any(s in haystack for s in ("employment agreement", "relieving letter", "relieving_letter", "resignation acceptance", "resignation letter", "no dues", "internship offer", "offer letter"))
        and not any(b in haystack for b in ("iim", "pgp", "admission", "jee"))
    ):
        if category != "Job Docs/Offers & Letters":
            return "Job Docs/Offers & Letters", "[Policy: Employment Letter -> Job Docs/Offers & Letters]"
        return category, None

    return category, None


def classify_read_result(
    read_res: FileReadResult,
    *,
    rules: Optional[dict[str, Any]] = None,
    rules_path: str | Path = DEFAULT_RULES_PATH,
    user_context: Optional[dict[str, Any]] = None,
    backend: BackendType = DEFAULT_BACKEND,
    model: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    enable_logo_lookup: bool = False,
) -> FileClassification:
    """Classify a single FileReadResult using Gemini Flash (multimodal) or local Ollama."""
    active_rules = rules if rules is not None else load_rules(rules_path)
    paths_cfg = active_rules.get("paths") or {}
    if user_context is None:
        ctx_file = paths_cfg.get("user_context_file")
        ctx_path = (_PROJECT_ROOT / ctx_file) if ctx_file else DEFAULT_USER_CONTEXT_PATH
        active_context = load_user_context(ctx_path)
    else:
        active_context = user_context

    valid_folders = extract_valid_folders(active_rules)
    classification_cfg = active_rules.get("classification") or {}
    naming_cfg = active_rules.get("naming") or {}

    confidence_threshold = int(classification_cfg.get("confidence_threshold", 75))
    review_folder = str(paths_cfg.get("review_folder", "Needs_Review"))
    max_length = int(naming_cfg.get("max_length", 60))
    ext = read_res.path.suffix.lower()

    # 1. Deterministic non-text media/utility routing (Videos, Audio, Installers, Archives, Ebooks, Design, Code)
    if read_res.route == "deterministic" and read_res.deterministic_folder:
        stem = read_res.path.stem
        folder = read_res.deterministic_folder
        base_name = (
            sanitize_token(folder, max_len=40, fallback="Media")
            if is_generic_media_stem(stem)
            else sanitize_token(stem, max_len=50, fallback=sanitize_token(folder))
        )
        clean_name = build_clean_filename(
            doc_name=base_name,
            date_str=read_res.date_hint,
            extension=ext,
            is_image_category=False,
            max_length=max_length,
        )
        return FileClassification(
            date_str=read_res.date_hint,
            vendor="Local",
            category=folder,
            clean_filename=clean_name,
            confidence=100,
            reason=f"Extension routing ({ext} -> {folder}/).",
            needs_review=False,
            routing_method="deterministic",
        )

    # 2. Unreadable / encrypted / unsupported files -> Needs_Review with original filename preserved
    can_use_gemini_vision = backend == "gemini" and (read_res.is_image or ext == ".pdf")
    if read_res.route == "needs_review" or (not (read_res.text or "").strip() and not can_use_gemini_vision):
        reason = read_res.error or "No extractable content available for automatic classification."
        return FileClassification(
            date_str=read_res.date_hint,
            vendor="Unknown",
            category=review_folder,
            clean_filename=read_res.path.name,
            confidence=0,
            reason=reason[:280],
            needs_review=True,
            routing_method="fallback",
        ).apply_rules_guardrails(
            valid_folders=valid_folders,
            confidence_threshold=confidence_threshold,
            review_folder=review_folder,
            original_filename=read_res.path.name,
        )

    # 3. LLM Primary Classification (Gemini Flash Multimodal OR Local Ollama)
    reference_faces: list[tuple[str, bytes]] = []
    if read_res.is_image:
        ref_dir_cfg = paths_cfg.get("reference_faces_dir")
        ref_dir = (_PROJECT_ROOT / ref_dir_cfg) if ref_dir_cfg else DEFAULT_REFERENCE_FACES_DIR
        reference_faces = load_reference_faces(ref_dir)
        # Dynamically include dedicated folders for any user-saved people in reference_faces/
        for person_name, _ in reference_faces:
            person_folder = f"Images/{person_name}'s Images"
            if not any(k.lower() == person_folder.lower() for k in valid_folders):
                valid_folders[person_folder] = {
                    "category_key": "Images",
                    "subcategory_key": person_name,
                    "type": "image",
                    "retention": "personal_media",
                    "routing": "ai",
                    "description": f"Photos featuring {person_name} (recognized from saved reference faces).",
                }

    ai_folders = _get_ai_folders(valid_folders, allow_image_folders=read_res.is_image)
    allowed_folder_list = list(ai_folders.keys())
    known_face_names = [name for name, _ in reference_faces]
    system_prompt, user_prompt = _build_classification_prompt(
        read_res,
        active_rules,
        ai_folders,
        user_context=active_context,
        known_face_names=known_face_names,
    )

    active_model = model or (DEFAULT_GEMINI_MODEL if backend == "gemini" else DEFAULT_OLLAMA_MODEL)
    used_vision = read_res.route == "ai_vision"

    try:
        if backend == "gemini":
            # Speed optimization: send compact JPEG ONLY for images or scanned/sparse PDFs (<250 chars text)
            extracted_len = len((read_res.text or "").strip())
            needs_visual = read_res.is_image or (read_res.path.suffix.lower() == ".pdf" and extracted_len < 250)
            visual_bytes = _render_compact_jpeg(read_res.path, max_dim=640) if needs_visual else None
            if visual_bytes and (read_res.is_image or extracted_len < 60):
                used_vision = True
            llm_out = _call_gemini_classifier(
                system_prompt,
                user_prompt,
                allowed_folder_list,
                image_bytes=visual_bytes,
                reference_faces=reference_faces if read_res.is_image else None,
                model=active_model,
            )
        else:
            json_schema = _build_ollama_schema(allowed_folder_list)
            llm_out = _call_ollama_classifier(
                system_prompt,
                user_prompt,
                json_schema,
                model=active_model,
                timeout=timeout,
            )
    except (urllib.error.URLError, Exception) as exc:
        return FileClassification(
            date_str=read_res.date_hint,
            vendor="Unknown",
            category=review_folder,
            clean_filename=read_res.path.name,
            confidence=0,
            reason=f"{backend.capitalize()} classification error: {exc}"[:280],
            needs_review=True,
            routing_method="fallback",
        ).apply_rules_guardrails(
            valid_folders=valid_folders,
            confidence_threshold=confidence_threshold,
            review_folder=review_folder,
            original_filename=read_res.path.name,
        )

    is_scanner = read_res.path.name.lower().startswith(("adobe scan", "camscanner", "scan"))
    chosen_date = normalize_date_str(llm_out.date_str, fallback="0000-00-00")
    date_from_mtime = False
    if chosen_date == "0000-00-00" and read_res.date_hint and not (is_scanner and read_res.date_source in {"mtime", "pdf_meta"}):
        chosen_date = normalize_date_str(read_res.date_hint, fallback="0000-00-00")
        date_from_mtime = read_res.date_source == "mtime"

    # 4. Lightweight post-LLM guardrails ONLY for tiny local Ollama fallback (Gemini classifies purely from rules.yaml)
    if backend == "ollama":
        final_category, policy_note = _apply_policy_guardrails(
            llm_out.category, llm_out.summary, read_res, valid_folders
        )
        final_reason = f"{policy_note} {llm_out.summary}" if policy_note else llm_out.summary
    else:
        final_category = llm_out.category
        final_reason = llm_out.summary

    target_meta = valid_folders.get(final_category) or {}
    is_image_cat = target_meta.get("type") == "image" or final_category.startswith("Images/")

    resolved_vendor = resolve_org_alias(llm_out.vendor, active_context) or llm_out.vendor
    logo_vendor_to_prepend: Optional[str] = None
    if (
        backend == "ollama"
        and enable_logo_lookup
        and not is_image_cat
        and read_res.path.suffix.lower() == ".pdf"
        and sanitize_vendor_prefix(resolved_vendor) is None
        and (
            final_category.startswith("Job Docs")
            or final_category in {"Mixed Receipts", "Tickets & Travel"}
        )
    ):
        mapped_logo = resolve_org_alias(extract_pdf_header_vendor(read_res.path), active_context)
        if mapped_logo:
            resolved_vendor = mapped_logo
            logo_vendor_to_prepend = mapped_logo
            final_reason = f"[Logo: {mapped_logo}] {final_reason}"

    clean_name = build_clean_filename(
        doc_name=llm_out.proposed_name,
        date_str=chosen_date,
        extension=ext,
        is_image_category=is_image_cat,
        vendor=logo_vendor_to_prepend,
        user_context=active_context,
        date_from_mtime=date_from_mtime,
        max_length=max_length,
    )

    routing_method = "ai_vision" if used_vision else "ai_text"
    flag_unknown_face = bool(read_res.is_image and is_image_cat and getattr(llm_out, "has_unknown_face", False))
    found_people = (
        [str(p).strip() for p in (getattr(llm_out, "detected_people", None) or []) if str(p).strip()]
        if (read_res.is_image and is_image_cat)
        else []
    )
    classified = FileClassification(
        date_str=chosen_date,
        vendor=resolved_vendor,
        category=final_category,
        clean_filename=clean_name,
        confidence=llm_out.confidence,
        reason=final_reason[:300],
        needs_review=False,
        routing_method=routing_method,
        has_unknown_face=flag_unknown_face,
        detected_people=found_people,
    )

    return classified.apply_rules_guardrails(
        valid_folders=valid_folders,
        confidence_threshold=confidence_threshold,
        review_folder=review_folder,
        original_filename=read_res.path.name,
    )


TEXT_BATCH_SIZE = 8
VISUAL_BATCH_SIZE = 4
MAX_BATCH_TEXT_CHARS = 1800


def _call_gemini_batch_classifier(
    system_prompt: str,
    contents: list[Any],
    allowed_folders: list[str],
    *,
    model: str = DEFAULT_GEMINI_MODEL,
) -> BatchClassificationOutput:
    """Call Gemini Flash once for a batch of files and return strict structured JSON."""
    strict_system = (
        system_prompt
        + "\n\nBATCH MODE RULES:\n"
        + "- You are classifying MULTIPLE files at once, each marked `FILE #0`, `FILE #1`, etc.\n"
        + "- Return ONE entry in `items` for EVERY `file_index` provided, judging each file independently.\n"
        + "- NEVER mix companies, dates, or people between different files.\n"
        + "\nSTRICT CATEGORY ENUM (every item's `category` MUST exactly equal one of these strings):\n"
        + json.dumps(allowed_folders)
    )
    raw = _generate_gemini_json(
        contents=contents,
        system_instruction=strict_system,
        response_schema=BatchClassificationOutput,
        preferred_model=model,
    )
    return BatchClassificationOutput.model_validate_json(raw)


def classify_batch_gemini(
    read_results: list[FileReadResult],
    *,
    rules: Optional[dict[str, Any]] = None,
    rules_path: str | Path = DEFAULT_RULES_PATH,
    user_context: Optional[dict[str, Any]] = None,
    model: Optional[str] = None,
    is_visual_batch: bool = False,
) -> list[FileClassification]:
    """Classify a homogeneous batch of text docs (up to 8) or images/scans (up to 4) in ONE Gemini call.

    Falls back cleanly to single-file `classify_read_result()` for any missing or failed item.
    """
    if not read_results:
        return []
    if len(read_results) == 1:
        return [
            classify_read_result(
                read_results[0],
                rules=rules,
                rules_path=rules_path,
                user_context=user_context,
                backend="gemini",
                model=model,
            )
        ]

    from google.genai import types

    active_rules = rules if rules is not None else load_rules(rules_path)
    paths_cfg = active_rules.get("paths") or {}
    if user_context is None:
        ctx_file = paths_cfg.get("user_context_file")
        ctx_path = (_PROJECT_ROOT / ctx_file) if ctx_file else DEFAULT_USER_CONTEXT_PATH
        active_context = load_user_context(ctx_path)
    else:
        active_context = user_context

    valid_folders = extract_valid_folders(active_rules)
    classification_cfg = active_rules.get("classification") or {}
    naming_cfg = active_rules.get("naming") or {}
    confidence_threshold = int(classification_cfg.get("confidence_threshold", 75))
    review_folder = str(paths_cfg.get("review_folder", "Needs_Review"))
    max_length = int(naming_cfg.get("max_length", 60))
    active_model = model or DEFAULT_GEMINI_MODEL

    has_any_image = any(r.is_image for r in read_results)
    reference_faces: list[tuple[str, bytes]] = []
    if has_any_image:
        ref_dir_cfg = paths_cfg.get("reference_faces_dir")
        ref_dir = (_PROJECT_ROOT / ref_dir_cfg) if ref_dir_cfg else DEFAULT_REFERENCE_FACES_DIR
        reference_faces = load_reference_faces(ref_dir)
        for person_name, _ in reference_faces:
            person_folder = f"Images/{person_name}'s Images"
            if not any(k.lower() == person_folder.lower() for k in valid_folders):
                valid_folders[person_folder] = {
                    "category_key": "Images",
                    "subcategory_key": person_name,
                    "type": "image",
                    "retention": "personal_media",
                    "routing": "ai",
                    "description": f"Photos featuring {person_name} (recognized from saved reference faces).",
                }

    ai_folders = _get_ai_folders(valid_folders, allow_image_folders=has_any_image)
    allowed_folder_list = list(ai_folders.keys())
    known_face_names = [name for name, _ in reference_faces]

    # Reuse the exact single-file system prompt (using first item's is_image flag for face guidance)
    dummy_for_prompt = read_results[0]
    if has_any_image and not dummy_for_prompt.is_image:
        for r in read_results:
            if r.is_image:
                dummy_for_prompt = r
                break
    system_prompt, _ = _build_classification_prompt(
        dummy_for_prompt,
        active_rules,
        ai_folders,
        user_context=active_context,
        known_face_names=known_face_names,
    )

    contents: list[Any] = []
    if has_any_image and reference_faces:
        contents.append("KNOWN REFERENCE FACES (use ONLY to identify people in the target photos below):")
        for person_name, ref_bytes in reference_faces:
            contents.append(f"Reference photo of {person_name}:")
            contents.append(types.Part.from_bytes(data=ref_bytes, mime_type="image/jpeg"))

    used_vision_flags: list[bool] = []
    for idx, res in enumerate(read_results):
        is_scanner = res.path.name.lower().startswith(("adobe scan", "camscanner", "scan"))
        if is_scanner and res.date_source in {"mtime", "pdf_meta"}:
            date_line = "Date Hint: (scanner timestamp hidden — read true date/year from content)"
        else:
            date_line = f"Date Hint ({res.date_source}): {res.date_hint}"
        snippet = (res.text or "").strip()[:MAX_BATCH_TEXT_CHARS]
        header = (
            f"\n=== FILE #{idx} ===\n"
            f"Filename Hint: {_filename_hint_for_prompt(res.path.name)}\n"
            f"Extension: {res.path.suffix.lower()} | Is Image File: {res.is_image}\n"
            f"Folder Hint: {res.parent_folder}\n"
            f"{date_line}\n"
        )
        if snippet:
            header += f"--- TEXT ---\n{snippet}\n--- END TEXT ---"
        else:
            header += "(No selectable text — inspect the attached image right below!)"
        contents.append(header)

        visual_bytes: Optional[bytes] = None
        if is_visual_batch or res.is_image or (res.path.suffix.lower() == ".pdf" and len(snippet) < 250):
            visual_bytes = _render_compact_jpeg(res.path, max_dim=640)
        if visual_bytes:
            contents.append(types.Part.from_bytes(data=visual_bytes, mime_type="image/jpeg"))
            used_vision_flags.append(res.is_image or len(snippet) < 60)
        else:
            used_vision_flags.append(False)

    by_index: dict[int, Any] = {}
    try:
        batch_out = _call_gemini_batch_classifier(
            system_prompt,
            contents,
            allowed_folder_list,
            model=active_model,
        )
        for item in batch_out.items:
            if 0 <= item.file_index < len(read_results) and item.file_index not in by_index:
                by_index[item.file_index] = item
    except Exception:
        by_index = {}

    final_results: list[FileClassification] = []
    for idx, res in enumerate(read_results):
        llm_out = by_index.get(idx)
        if llm_out is None:
            # Automatic single-file fallback for any missing/failed entry
            final_results.append(
                classify_read_result(
                    res,
                    rules=active_rules,
                    user_context=active_context,
                    backend="gemini",
                    model=active_model,
                )
            )
            continue

        is_scanner = res.path.name.lower().startswith(("adobe scan", "camscanner", "scan"))
        chosen_date = normalize_date_str(llm_out.date_str, fallback="0000-00-00")
        date_from_mtime = False
        if chosen_date == "0000-00-00" and res.date_hint and not (is_scanner and res.date_source in {"mtime", "pdf_meta"}):
            chosen_date = normalize_date_str(res.date_hint, fallback="0000-00-00")
            date_from_mtime = res.date_source == "mtime"

        final_category = llm_out.category
        target_meta = valid_folders.get(final_category) or {}
        is_image_cat = target_meta.get("type") == "image" or final_category.startswith("Images/")
        resolved_vendor = resolve_org_alias(llm_out.vendor, active_context) or llm_out.vendor

        clean_name = build_clean_filename(
            doc_name=llm_out.proposed_name,
            date_str=chosen_date,
            extension=res.path.suffix.lower(),
            is_image_category=is_image_cat,
            vendor=None,
            user_context=active_context,
            date_from_mtime=date_from_mtime,
            max_length=max_length,
        )
        flag_unknown_face = bool(res.is_image and is_image_cat and getattr(llm_out, "has_unknown_face", False))
        found_people = (
            [str(p).strip() for p in (getattr(llm_out, "detected_people", None) or []) if str(p).strip()]
            if (res.is_image and is_image_cat)
            else []
        )
        classified = FileClassification(
            date_str=chosen_date,
            vendor=resolved_vendor,
            category=final_category,
            clean_filename=clean_name,
            confidence=llm_out.confidence,
            reason=llm_out.summary[:300],
            needs_review=False,
            routing_method="ai_vision" if used_vision_flags[idx] else "ai_text",
            has_unknown_face=flag_unknown_face,
            detected_people=found_people,
        ).apply_rules_guardrails(
            valid_folders=valid_folders,
            confidence_threshold=confidence_threshold,
            review_folder=review_folder,
            original_filename=res.path.name,
        )
        final_results.append(classified)

    return final_results


def classify_file(
    file_path: str | Path,
    *,
    rules: Optional[dict[str, Any]] = None,
    rules_path: str | Path = DEFAULT_RULES_PATH,
    backend: BackendType = DEFAULT_BACKEND,
    model: Optional[str] = None,
    enable_vision: bool = True,
) -> list[tuple[FileReadResult, FileClassification]]:
    """End-to-end read + classify for a file (or all extracted files inside an archive)."""
    active_rules = rules if rules is not None else load_rules(rules_path)
    # On Gemini backend, skip local Ollama VLM in reader — Gemini inspects images/PDFs natively!
    reader_vision = enable_vision and (backend == "ollama")
    read_results = read_file(file_path, rules=active_rules, enable_vision=reader_vision)
    return [
        (
            r,
            classify_read_result(
                r,
                rules=active_rules,
                backend=backend,
                model=model,
                enable_logo_lookup=enable_vision and backend == "ollama",
            ),
        )
        for r in read_results
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dual-backend file classifier (Gemini Flash multimodal OR 100% offline Ollama)."
    )
    parser.add_argument("paths", nargs="+", help="File paths to classify")
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Path to rules.yaml")
    parser.add_argument("--backend", choices=["gemini", "ollama"], default=DEFAULT_BACKEND, help="AI backend")
    parser.add_argument("--model", default=None, help="Override model name for chosen backend")
    parser.add_argument("--no-vision", action="store_true", help="Skip local Ollama VLM")
    args = parser.parse_args()

    rules = load_rules(args.rules)
    outputs = []
    for raw_path in args.paths:
        t0 = time.perf_counter()
        pairs = classify_file(
            raw_path,
            rules=rules,
            backend=args.backend,
            model=args.model,
            enable_vision=not args.no_vision,
        )
        elapsed = time.perf_counter() - t0
        for read_res, cls in pairs:
            outputs.append(
                {
                    "source_file": str(read_res.path),
                    "backend": args.backend,
                    "elapsed_sec": round(elapsed, 2),
                    **cls.model_dump(),
                }
            )

    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
