"""Smart Folder Organizer — Planner, Collision Guard, Apply & Undo Engine.

Features:
- Recursive inbox discovery (skips .DS_Store / hidden macOS metadata files)
- SHA-256 identical-content deduplication (keep_latest_only -> _Duplicates_Removed/)
- 2-phase Ollama batching + PDF header logo VLM + cross-doc batch context enrichment
- Collision protection: never overwrites existing files (auto-appends _2, _3, ...)
- Atomic transaction log (history.json) with batch_id and 1-command --undo reversal
- Clean Rich tables for --dry-run, --apply, --undo, and --history
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.classifier import (
    BackendType,
    DEFAULT_BACKEND,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TEXT_MODEL,
    TEXT_BATCH_SIZE,
    VISUAL_BATCH_SIZE,
    classify_batch_gemini,
    classify_read_result,
)
from src.extract_image import extract_image_details, extract_pdf_header_vendor
from src.face_engine import (
    LocalImageAnalysis,
    classify_image_locally,
    cluster_unknown_face_analyses,
    face_models_ready,
    should_route_image_to_doc_ai,
)
from src.face_memory import DEFAULT_REFERENCE_FACES_DIR
from src.models import (
    DEFAULT_USER_CONTEXT_PATH,
    FileClassification,
    build_clean_filename,
    extract_valid_folders,
    load_user_context,
    resolve_org_alias,
    sanitize_preserved_filename,
    sanitize_vendor_prefix,
)
from src.reader import DEFAULT_RULES_PATH, FileReadResult, load_rules, read_file

ActionType = Literal["MOVE", "REVIEW", "DUPLICATE", "REDUNDANT"]
DEFAULT_HISTORY_PATH = _PROJECT_ROOT / "history.json"
MIN_UNKNOWN_FACE_PHOTOS_TO_ASK = 3  # Only ask user when >2 photos of the same unrecognized person appear


def _resolve_friends_folder(valid_folders: dict[str, dict[str, Any]]) -> str:
    """Return the configured Friends images folder, falling back to Images/Others."""
    for folder in valid_folders:
        if folder.lower() == "images/prasiddha's friends images":
            return folder
    for folder in valid_folders:
        if "friends" in folder.lower():
            return folder
    return "Images/Others"


@dataclass
class PlannedMove:
    """Single proposed file operation produced by plan_moves()."""

    source_path: Path
    source_display: str
    action: ActionType
    target_folder: str
    target_filename: str
    destination_path: Path
    confidence: int
    routing_method: str
    reason: str
    sha256: str
    source_archive: Optional[Path] = None
    duplicate_of: Optional[str] = None
    collision_renamed: bool = False
    has_unknown_face: bool = False
    detected_people: list[str] = field(default_factory=list)
    face_cluster_id: Optional[str] = None


IGNORED_LAUNCHER_NAMES = {
    "smart folder organizer.command",
    "00_open_smart_folder_organizer.command",
    "00_open_smart_folder_organizer.webloc",
    "launch_organizer.command",
}
IGNORED_BUNDLE_SUFFIXES = (
    ".app",
    ".framework",
    ".bundle",
    ".plugin",
    ".kext",
    ".xcodeproj",
    ".xcworkspace",
    ".photoslibrary",
    ".musiclibrary",
    ".tvlibrary",
    ".rtfd",
    ".lproj",
)
IGNORED_DIR_NAMES = {
    "__macosx",
    "__pycache__",
    "node_modules",
    ".git",
    ".venv",
    "venv",
}


def _is_ignored_dir(name: str) -> bool:
    low = name.lower()
    if low.startswith(".") or low in IGNORED_DIR_NAMES:
        return True
    return low.endswith(IGNORED_BUNDLE_SUFFIXES)


def discover_inbox_files(inbox_dir: str | Path) -> list[Path]:
    """Recursively find all non-hidden regular files inside inbox_dir.

    Never descends into macOS package bundles (.app, .photoslibrary, .framework, etc.),
    hidden folders, or dev folders (node_modules, .venv), and skips launchers / symlinks / .icloud stubs.
    """
    root = Path(inbox_dir)
    if not root.exists():
        return []

    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune macOS .app bundles, hidden folders, and dev folders in-place so os.walk never enters them
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            low_name = fname.lower()
            path = cur_dir / fname
            if low_name in IGNORED_LAUNCHER_NAMES or path.suffix.lower() in {".webloc", ".icloud"}:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            files.append(path)
    return files


def _safe_review_fallback(
    res: FileReadResult, review_folder: str, err: Exception | str
) -> FileClassification:
    """Guaranteed crash-proof Needs_Review fallback for any single corrupt/odd file."""
    return FileClassification(
        date_str=res.date_hint or "0000-00-00",
        vendor="Unknown",
        category=review_folder,
        clean_filename=sanitize_preserved_filename(res.path.name, max_length=100),
        confidence=0,
        reason=f"Auto-routed to {review_folder} safely: {err}"[:300],
        needs_review=True,
        routing_method="fallback",
    )


_VERSION_NOISE_TOKENS = {
    "copy",
    "duplicate",
    "dup",
    "final",
    "draft",
    "updated",
    "update",
    "edited",
    "edit",
    "revised",
    "revision",
    "new",
    "old",
    "latest",
    "signed",
    "unsigned",
    "compressed",
    "resized",
    "cropped",
    "backup",
    "bak",
    "temp",
    "tmp",
}
_VERSION_TOKEN_RE = re.compile(r"^(?:v|ver|version|rev|r|copy|final)\d+$", flags=re.IGNORECASE)
_SEQUENCE_PREFIX_TOKENS = {
    "sem",
    "semester",
    "class",
    "part",
    "page",
    "term",
    "year",
    "month",
    "q",
    "quarter",
    "module",
    "unit",
    "chapter",
    "phase",
    "stage",
    "round",
    "day",
    "set",
    "no",
    "num",
    "tier",
    "level",
    "grade",
}


def canonical_version_key(filename: str) -> str:
    """Normalize a filename stem to detect multiple versions of the same file within one category.

    Strips version/copy markers (`v1`, `v2`, `final`, `draft`, `copy`, `signed`, `(1)`, trailing `_2`)
    while preserving dates (`2024-04` vs `2024-05`) and meaningful numbers (`Class_10`, `Sem_1`).
    """
    stem = Path(filename).stem.lower().strip()
    stem = re.sub(r"\(\s*\d+\s*\)", " ", stem)
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    kept: list[str] = []
    for tok in tokens:
        if tok in _VERSION_NOISE_TOKENS or _VERSION_TOKEN_RE.match(tok):
            continue
        kept.append(tok)

    while len(kept) >= 2 and kept[-1].isdigit() and len(kept[-1]) <= 2:
        prev = kept[-2]
        if prev in _SEQUENCE_PREFIX_TOKENS or prev.isdigit():
            break
        kept.pop()

    return "_".join(kept) or re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def _move_recency_key(item: PlannedMove) -> tuple[float, int, str]:
    """Rank competing versions within a category so the latest/best copy stays in the main folder."""
    try:
        st = item.source_path.stat()
        mtime, size = st.st_mtime, st.st_size
    except OSError:
        mtime, size = 0.0, 0
    return (mtime, size, item.source_display.lower())


def _route_possibly_redundant_versions(
    planned: list[PlannedMove],
    output_root: Path,
    *,
    subfolder_name: str = "Possibly Redundant",
    skip_folders: set[str],
) -> None:
    """Route alternate versions of the same file within each category into `<Category>/Possibly Redundant/`."""
    groups: dict[tuple[str, str], list[PlannedMove]] = {}
    for item in planned:
        if item.action != "MOVE":
            continue
        if item.target_folder in skip_folders or item.target_folder.endswith(f"/{subfolder_name}"):
            continue
        # Photos in Images/* often share generic AI labels on the same date (e.g. Person_Portrait_YYYY-MM-DD.jpg);
        # keep distinct photos in the main folder with _2/_3 suffixes (exact duplicates are already SHA-256 deduped).
        if item.target_folder == "Images" or item.target_folder.startswith("Images/"):
            continue
        key = canonical_version_key(item.target_filename)
        if not key:
            continue
        groups.setdefault((item.target_folder, key), []).append(item)

    existing_by_folder: dict[str, dict[str, str]] = {}
    for target_folder in {tf for tf, _ in groups.keys()}:
        folder_path = output_root / target_folder
        existing_map: dict[str, str] = {}
        if folder_path.exists() and folder_path.is_dir():
            for f in sorted(folder_path.iterdir(), key=lambda p: p.name.lower()):
                if not f.is_file() or f.name.startswith("."):
                    continue
                if f.name.lower() in IGNORED_LAUNCHER_NAMES or f.suffix.lower() == ".webloc":
                    continue
                ekey = canonical_version_key(f.name)
                if ekey and ekey not in existing_map:
                    existing_map[ekey] = f.name
        existing_by_folder[target_folder] = existing_map

    for (target_folder, ckey), items in groups.items():
        existing_match = existing_by_folder.get(target_folder, {}).get(ckey)
        redundant_folder = f"{target_folder}/{subfolder_name}"

        if existing_match:
            for alt in items:
                alt.action = "REDUNDANT"
                alt.target_folder = redundant_folder
                alt.destination_path = output_root / redundant_folder / alt.target_filename
                alt.duplicate_of = existing_match
                alt.reason = (
                    f"Possible alternate version of existing '{existing_match}' — "
                    f"placed in {subfolder_name} for your call. {alt.reason}"
                )[:300]
            continue

        if len(items) <= 1:
            continue

        ranked = sorted(items, key=_move_recency_key, reverse=True)
        winner = ranked[0]
        for alt in ranked[1:]:
            alt.action = "REDUNDANT"
            alt.target_folder = redundant_folder
            alt.destination_path = output_root / redundant_folder / alt.target_filename
            alt.duplicate_of = winner.target_filename
            alt.reason = (
                f"Possible alternate version of '{winner.target_filename}' — "
                f"placed in {subfolder_name} for your call. {alt.reason}"
            )[:300]


def resolve_collision_path(
    target_path: Path, reserved_paths: Optional[set[Path]] = None
) -> tuple[Path, bool]:
    """Return a non-colliding path by appending _2, _3, ... if target exists or is reserved.

    Checks both the live filesystem AND any paths already reserved earlier in the same batch.
    Returns (resolved_path, was_renamed).
    """
    reserved = reserved_paths if reserved_paths is not None else set()
    candidate = target_path
    if not candidate.exists() and candidate.resolve() not in reserved:
        reserved.add(candidate.resolve())
        return candidate, False

    stem = target_path.stem
    suffix = target_path.suffix
    parent = target_path.parent
    counter = 2
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists() and candidate.resolve() not in reserved:
            reserved.add(candidate.resolve())
            return candidate, True
        counter += 1


def _file_recency_key(read_res: FileReadResult) -> tuple[float, str, str]:
    """Sort key so the newest identical copy wins keep_latest_only deduplication."""
    try:
        mtime = read_res.path.stat().st_mtime
    except OSError:
        mtime = 0.0
    date_key = read_res.date_hint if read_res.date_hint != "0000-00-00" else ""
    return (mtime, date_key, read_res.path.name)


def _display_source(read_res: FileReadResult, inbox_root: Path) -> str:
    if read_res.source_archive is not None:
        try:
            arc_rel = read_res.source_archive.relative_to(inbox_root)
        except ValueError:
            arc_rel = read_res.source_archive.name
        return f"{arc_rel} -> {read_res.path.name}"
    try:
        return str(read_res.path.relative_to(inbox_root))
    except ValueError:
        return read_res.path.name


def _date_to_ordinal(date_str: str) -> Optional[int]:
    """Convert YYYY-MM-DD / YYYY-MM / YYYY into an approximate ordinal day for proximity matching."""
    parts = [p for p in str(date_str or "").split("-") if p.isdigit()]
    if not parts or date_str == "0000-00-00":
        return None
    try:
        y = int(parts[0])
        m = int(parts[1]) if len(parts) >= 2 else 6
        d = int(parts[2]) if len(parts) >= 3 else 15
        return dt.date(y, max(1, min(12, m)), max(1, min(28, d))).toordinal()
    except ValueError:
        return None


def _vendor_needs_enrichment(cls: FileClassification) -> bool:
    if cls.needs_review or cls.routing_method == "deterministic":
        return False
    if sanitize_vendor_prefix(cls.vendor) is not None:
        return False
    return (
        cls.category.startswith("Job Docs")
        or cls.category.startswith("Education Docs")
        or cls.category in {"Mixed Receipts", "Tickets & Travel"}
    )


def _enrich_unknown_vendors(
    pairs: list[tuple[FileReadResult, FileClassification]],
    *,
    enable_logo_scan: bool,
    max_length: int,
    user_context: Optional[dict[str, Any]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> list[tuple[FileReadResult, FileClassification]]:
    """Fill missing company/issuer prefixes via (1) optional PDF header logo VLM and (2) cross-doc batch context."""
    ctx = user_context or {}
    enriched: list[tuple[FileReadResult, FileClassification]] = []
    logo_targets = [
        i
        for i, (res, cls) in enumerate(pairs)
        if enable_logo_scan and _vendor_needs_enrichment(cls) and res.path.suffix.lower() == ".pdf"
    ]
    logo_done = 0
    for idx, (res, cls) in enumerate(pairs):
        if idx in logo_targets:
            logo_done += 1
            if progress_callback:
                progress_callback(
                    0.82 + 0.14 * (logo_done / max(1, len(logo_targets))),
                    f"Deep logo scan ({logo_done}/{len(logo_targets)}): {res.path.name}",
                )
            logo_vendor = resolve_org_alias(extract_pdf_header_vendor(res.path), ctx)
            if logo_vendor:
                new_name = build_clean_filename(
                    doc_name=Path(cls.clean_filename).stem,
                    date_str=cls.date_str,
                    extension=res.path.suffix.lower(),
                    is_image_category=False,
                    vendor=logo_vendor,
                    category=cls.category,
                    user_context=ctx,
                    max_length=max_length,
                )
                cls = cls.model_copy(
                    update={
                        "vendor": logo_vendor,
                        "clean_filename": new_name,
                        "reason": f"Vendor '{logo_vendor}' read from PDF header logo. {cls.reason}"[:300],
                    }
                )
        enriched.append((res, cls))

    known_records: list[tuple[str, Optional[int], str, str]] = []
    for res, cls in enriched:
        v_prefix = sanitize_vendor_prefix(cls.vendor)
        if v_prefix and not cls.needs_review:
            group = cls.category.split("/")[0]
            known_records.append((group, _date_to_ordinal(cls.date_str), v_prefix, res.path.name))

    final_pairs: list[tuple[FileReadResult, FileClassification]] = []
    for res, cls in enriched:
        if _vendor_needs_enrichment(cls) and known_records:
            group = cls.category.split("/")[0]
            target_ord = _date_to_ordinal(cls.date_str)
            same_group = [rec for rec in known_records if rec[0] == group]

            best_match: Optional[tuple[str, str]] = None
            if same_group:
                raw_hay = f"{res.path.name} {res.text}".lower()
                for _, _, v_prefix, ref_name in same_group:
                    first_tok = v_prefix.split("_")[0].lower()
                    if len(first_tok) >= 3 and first_tok in raw_hay:
                        best_match = (v_prefix, ref_name)
                        break

                if best_match is None and target_ord is not None:
                    dated_peers = [
                        (abs(rec[1] - target_ord), rec[2], rec[3])
                        for rec in same_group
                        if rec[1] is not None
                    ]
                    dated_peers.sort(key=lambda x: x[0])
                    if dated_peers and dated_peers[0][0] <= 180:
                        best_match = (dated_peers[0][1], dated_peers[0][2])

            if best_match:
                inferred_vendor, ref_doc = best_match
                new_name = build_clean_filename(
                    doc_name=Path(cls.clean_filename).stem,
                    date_str=cls.date_str,
                    extension=res.path.suffix.lower(),
                    is_image_category=False,
                    vendor=inferred_vendor,
                    category=cls.category,
                    user_context=ctx,
                    max_length=max_length,
                )
                cls = cls.model_copy(
                    update={
                        "vendor": inferred_vendor,
                        "clean_filename": new_name,
                        "reason": f"Vendor '{inferred_vendor}' inferred from peer doc ({ref_doc}). {cls.reason}"[:300],
                    }
                )
        final_pairs.append((res, cls))
    return final_pairs


def plan_moves(
    inbox_dir: str | Path,
    output_dir: str | Path,
    *,
    rules: Optional[dict[str, Any]] = None,
    rules_path: str | Path = DEFAULT_RULES_PATH,
    backend: BackendType = DEFAULT_BACKEND,
    model: Optional[str] = None,
    enable_vision: bool = True,
    enable_logo_scan: bool = False,
    limit: Optional[int] = None,
    files: Optional[list[Path]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> list[PlannedMove]:
    """Build a complete collision-safe plan for inbox_dir without touching any source files."""
    active_rules = rules if rules is not None else load_rules(rules_path)
    inbox_root = Path(inbox_dir).resolve()
    output_root = Path(output_dir).resolve()

    paths_cfg = active_rules.get("paths") or {}
    dup_cfg = active_rules.get("duplicates") or {}
    duplicates_folder = str(paths_cfg.get("duplicates_folder", "_Duplicates_Removed"))
    dedup_enabled = bool(dup_cfg.get("enabled", True))

    discovered = list(files) if files is not None else discover_inbox_files(inbox_root)
    if limit is not None and limit > 0:
        discovered = discovered[:limit]
    if not discovered:
        return []

    # Phase A: Fast non-vision pass (pypdf, Office, text, archives, deterministic ext, SHA-256)
    if progress_callback:
        progress_callback(0.05, f"Reading & hashing {len(discovered)} file(s)...")
    review_folder_name = str(paths_cfg.get("review_folder", "Needs_Review"))
    staging_root = Path(tempfile.mkdtemp(prefix="sfo_plan_"))
    fast_results: list[FileReadResult] = []
    for path in discovered:
        try:
            fast_results.extend(
                read_file(
                    path,
                    rules=active_rules,
                    enable_vision=False,
                    zip_staging_root=staging_root,
                )
            )
        except Exception as exc:
            fast_results.append(
                FileReadResult(
                    path=path,
                    size_bytes=0,
                    sha256="",
                    route="needs_review",
                    extractor="error",
                    text="",
                    date_hint="0000-00-00",
                    date_source="none",
                    error=f"Unreadable file: {exc}"[:240],
                )
            )

    # Deduplicate identical SHA-256 content BEFORE running any VLM/LLM calls
    planned: list[PlannedMove] = []
    unique_to_process: list[FileReadResult] = []

    if dedup_enabled:
        by_hash: dict[str, list[FileReadResult]] = {}
        for res in fast_results:
            if res.sha256:
                by_hash.setdefault(res.sha256, []).append(res)

        winner_ids: set[int] = set()
        winner_label_by_hash: dict[str, str] = {}
        for h, group in by_hash.items():
            latest = max(group, key=_file_recency_key)
            winner_ids.add(id(latest))
            winner_label_by_hash[h] = _display_source(latest, inbox_root)

        for res in fast_results:
            if not res.sha256 or id(res) in winner_ids:
                unique_to_process.append(res)
            else:
                winner_name = winner_label_by_hash[res.sha256]
                safe_dup_name = sanitize_preserved_filename(res.path.name, max_length=100)
                planned.append(
                    PlannedMove(
                        source_path=res.path,
                        source_display=_display_source(res, inbox_root),
                        action="DUPLICATE",
                        target_folder=duplicates_folder,
                        target_filename=safe_dup_name,
                        destination_path=output_root / duplicates_folder / safe_dup_name,
                        confidence=100,
                        routing_method="sha256_dedup",
                        reason=f"Identical SHA-256 content to latest copy ({winner_name}); keeping latest only.",
                        sha256=res.sha256,
                        source_archive=res.source_archive,
                        duplicate_of=winner_name,
                    )
                )
    else:
        unique_to_process = fast_results

    # Phase B0: Ultra-fast 100% offline OpenCV YuNet + SFace local classification for photos (~50ms/image, 0 API calls)
    ctx_file = paths_cfg.get("user_context_file")
    active_context = load_user_context((_PROJECT_ROOT / ctx_file) if ctx_file else DEFAULT_USER_CONTEXT_PATH)
    valid_folders = extract_valid_folders(active_rules)
    owner_first = (active_context.get("owner") or {}).get("first_name", "Prasiddha")
    ref_dir_cfg = paths_cfg.get("reference_faces_dir")
    ref_dir = (_PROJECT_ROOT / ref_dir_cfg) if ref_dir_cfg else DEFAULT_REFERENCE_FACES_DIR

    local_image_classes: dict[int, FileClassification] = {}
    local_face_analyses: dict[int, LocalImageAnalysis] = {}
    face_clusters_by_idx: dict[int, str] = {}

    if enable_vision and face_models_ready():
        local_img_idxs = [
            i
            for i, res in enumerate(unique_to_process)
            if res.is_image and not should_route_image_to_doc_ai(res.path)
        ]
        for l_num, i in enumerate(local_img_idxs, start=1):
            res = unique_to_process[i]
            if progress_callback and (l_num == 1 or l_num % 5 == 0 or l_num == len(local_img_idxs)):
                progress_callback(
                    0.10 + 0.12 * (l_num / max(1, len(local_img_idxs))),
                    f"Local face & photo scan ({l_num}/{len(local_img_idxs)}): {res.path.name}",
                )
            try:
                cls, analysis = classify_image_locally(
                    res.path,
                    date_hint=res.date_hint,
                    valid_folders=valid_folders,
                    owner_name=owner_first,
                    ref_dir=ref_dir,
                )
                local_image_classes[i] = cls
                if analysis.unknown_faces:
                    local_face_analyses[i] = analysis
            except Exception as exc:
                local_image_classes[i] = _safe_review_fallback(res, review_folder_name, exc)

        if local_face_analyses:
            clustered = cluster_unknown_face_analyses(local_face_analyses)
            cluster_counts: dict[str, int] = {}
            for _idx_pos, (cid, _crop) in clustered.items():
                cluster_counts[cid] = cluster_counts.get(cid, 0) + 1

            friends_folder = _resolve_friends_folder(valid_folders)
            for idx_pos, (cid, _crop) in clustered.items():
                cnt = cluster_counts[cid]
                if cnt >= MIN_UNKNOWN_FACE_PHOTOS_TO_ASK:
                    face_clusters_by_idx[idx_pos] = cid
                else:
                    # 1–2 photos of an unrecognized person: move straight to Friends without prompting
                    prev_cls = local_image_classes.get(idx_pos)
                    if prev_cls is not None:
                        local_image_classes[idx_pos] = prev_cls.model_copy(
                            update={
                                "category": friends_folder,
                                "has_unknown_face": False,
                                "reason": (
                                    f"Local SFace: {cnt} photo(s) of unrecognized person (<=2) — "
                                    f"moved to {friends_folder}."
                                )[:300],
                            }
                        )

    # Phase B1: Only needed on local Ollama backend for scanned PDFs / doc-named images not handled by Phase B0
    if backend == "ollama" and enable_vision:
        vision_items = [
            res
            for i, res in enumerate(unique_to_process)
            if i not in local_image_classes
            and res.route == "ai_vision"
            and res.extractor == "ollama_vision_skipped"
        ]
        for v_idx, res in enumerate(vision_items, start=1):
            if progress_callback:
                progress_callback(
                    0.22 + 0.18 * (v_idx / max(1, len(vision_items))),
                    f"Reading scanned doc ({v_idx}/{len(vision_items)}): {res.path.name}",
                )
            vis_res = extract_image_details(res.path)
            res.elapsed_ms += vis_res.elapsed_sec * 1000
            if vis_res.error:
                res.route = "needs_review"
                res.extractor = "ollama_vision"
                res.error = vis_res.error
            else:
                res.extractor = "ollama_vision"
                res.text = vis_res.summary
                if vis_res.exif_date and res.date_source == "mtime":
                    res.date_hint = vis_res.exif_date
                    res.date_source = "exif"

    # Phase B2: Classify remaining non-photo items (multi-file Gemini batching; sequential for local Ollama)
    active_model = model or (DEFAULT_GEMINI_MODEL if backend == "gemini" else DEFAULT_OLLAMA_MODEL)
    ordered_results: list[Optional[tuple[FileReadResult, FileClassification]]] = [None] * len(unique_to_process)
    done_count = 0
    for i, cls in local_image_classes.items():
        ordered_results[i] = (unique_to_process[i], cls)
        done_count += 1

    remaining_indices = [i for i in range(len(unique_to_process)) if i not in local_image_classes]
    total_unique = max(1, len(unique_to_process))

    if backend == "gemini" and len(remaining_indices) > 1:
        text_indices: list[int] = []
        visual_indices: list[int] = []

        # 1) Instant 0-API-call items (deterministic extensions & unreadable needs_review)
        for i in remaining_indices:
            res = unique_to_process[i]
            if res.route in {"deterministic", "needs_review"}:
                try:
                    cls = classify_read_result(
                        res,
                        rules=active_rules,
                        user_context=active_context,
                        backend=backend,
                        model=active_model,
                        enable_logo_lookup=False,
                    )
                except Exception as exc:
                    cls = _safe_review_fallback(res, review_folder_name, exc)
                ordered_results[i] = (res, cls)
                done_count += 1
            elif res.is_image or (res.path.suffix.lower() == ".pdf" and len((res.text or "").strip()) < 250):
                visual_indices.append(i)
            else:
                text_indices.append(i)

        # 2) Pack into multi-file Gemini batches (8 text docs/call, 4 doc-images or scanned PDFs/call)
        batches: list[tuple[list[int], bool]] = []
        for start in range(0, len(text_indices), TEXT_BATCH_SIZE):
            batches.append((text_indices[start : start + TEXT_BATCH_SIZE], False))
        for start in range(0, len(visual_indices), VISUAL_BATCH_SIZE):
            batches.append((visual_indices[start : start + VISUAL_BATCH_SIZE], True))

        if batches:
            max_workers = min(3, len(batches))
            if progress_callback:
                progress_callback(
                    0.22 + 0.63 * (done_count / total_unique),
                    f"Classifying {len(text_indices) + len(visual_indices)} doc(s) in {len(batches)} Gemini batch(es)...",
                )

            def _run_batch(idxs: list[int], is_vis: bool) -> list[FileClassification]:
                batch_items = [unique_to_process[i] for i in idxs]
                return classify_batch_gemini(
                    batch_items,
                    rules=active_rules,
                    user_context=active_context,
                    model=active_model,
                    is_visual_batch=is_vis,
                )

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_idxs = {
                    pool.submit(_run_batch, idxs, is_vis): idxs
                    for idxs, is_vis in batches
                }
                for fut in as_completed(future_to_idxs):
                    idxs = future_to_idxs[fut]
                    try:
                        batch_classes = fut.result()
                    except Exception as exc:
                        batch_classes = [
                            _safe_review_fallback(unique_to_process[idx_pos], review_folder_name, exc)
                            for idx_pos in idxs
                        ]
                    for idx_pos, cls in zip(idxs, batch_classes):
                        ordered_results[idx_pos] = (unique_to_process[idx_pos], cls)
                        done_count += 1
                    if progress_callback:
                        last_name = unique_to_process[idxs[-1]].path.name
                        progress_callback(
                            0.22 + 0.63 * (done_count / total_unique),
                            f"Classified ({done_count}/{total_unique}) · latest: {last_name}",
                        )
    else:
        for i in remaining_indices:
            res = unique_to_process[i]
            done_count += 1
            if progress_callback:
                progress_callback(
                    0.22 + 0.63 * (done_count / total_unique),
                    f"Classifying ({done_count}/{total_unique}) via {backend} ({active_model}): {res.path.name}",
                )
            if backend == "ollama" and not enable_vision and res.route == "ai_vision" and res.extractor == "ollama_vision_skipped":
                res.route = "needs_review"
                res.error = "Vision skipped (--no-vision flag); re-run with vision enabled."

            try:
                cls = classify_read_result(
                    res,
                    rules=active_rules,
                    user_context=active_context,
                    backend=backend,
                    model=active_model,
                    enable_logo_lookup=False,
                )
            except Exception as exc:
                cls = _safe_review_fallback(res, review_folder_name, exc)
            ordered_results[i] = (res, cls)

    classified_pairs: list[tuple[FileReadResult, FileClassification]] = [
        pair for pair in ordered_results if pair is not None
    ]
    cluster_by_path: dict[Path, str] = {
        unique_to_process[i].path: cid for i, cid in face_clusters_by_idx.items()
    }

    # Phase B3: Enrich any remaining unknown vendors via optional local logo VLM (Ollama) + cross-doc batch context
    if progress_callback:
        progress_callback(0.88, "Checking cross-document context...")
    max_length = int((active_rules.get("naming") or {}).get("max_length", 60))
    classified_pairs = _enrich_unknown_vendors(
        classified_pairs,
        enable_logo_scan=(backend == "ollama" and enable_vision and enable_logo_scan),
        max_length=max_length,
        user_context=active_context,
        progress_callback=progress_callback,
    )
    if progress_callback:
        progress_callback(1.0, "Dry-run plan ready!")

    for res, cls in classified_pairs:
        action: ActionType = "REVIEW" if cls.needs_review else "MOVE"
        planned.append(
            PlannedMove(
                source_path=res.path,
                source_display=_display_source(res, inbox_root),
                action=action,
                target_folder=cls.category,
                target_filename=cls.clean_filename,
                destination_path=output_root / cls.category / cls.clean_filename,
                confidence=cls.confidence,
                routing_method=cls.routing_method,
                reason=cls.reason,
                sha256=res.sha256,
                source_archive=res.source_archive,
                has_unknown_face=cls.has_unknown_face,
                detected_people=list(cls.detected_people),
                face_cluster_id=cluster_by_path.get(res.path),
            )
        )

    # Sort deterministically before multi-version & collision handling
    planned.sort(key=lambda item: item.source_display.lower())

    # Phase B4: Route multiple non-identical versions of the same file within each category -> `<Category>/Possibly Redundant/`
    dup_cfg = active_rules.get("duplicates") or {}
    if dup_cfg.get("possibly_redundant_enabled", True):
        pr_subfolder = str(dup_cfg.get("possibly_redundant_subfolder", "Possibly Redundant")).strip("/") or "Possibly Redundant"
        review_folder_name = str(paths_cfg.get("review_folder", "Needs_Review"))
        _route_possibly_redundant_versions(
            planned,
            output_root,
            subfolder_name=pr_subfolder,
            skip_folders={duplicates_folder, review_folder_name},
        )

    # Phase C: Collision Protection (checks live disk + within-batch duplicates -> appends _2, _3, ...)
    reserved: set[Path] = set()
    for item in planned:
        resolved_dest, renamed = resolve_collision_path(item.destination_path, reserved)
        item.destination_path = resolved_dest
        item.target_filename = resolved_dest.name
        item.collision_renamed = renamed
        if renamed:
            item.reason = f"Collision protected (-> {resolved_dest.name}). {item.reason}"[:300]

    return planned


# ==================== TRANSACTION LOG (history.json) & APPLY / UNDO ====================


def load_history(history_path: str | Path = DEFAULT_HISTORY_PATH) -> dict[str, Any]:
    """Load transaction history JSON (returns empty structure if not yet created)."""
    path = Path(history_path)
    if not path.exists():
        return {"version": 1, "batches": []}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "batches" not in data:
        return {"version": 1, "batches": []}
    return data


def save_history(history: dict[str, Any], history_path: str | Path = DEFAULT_HISTORY_PATH) -> None:
    """Atomically write history.json using a temp file + os.replace."""
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    os.replace(tmp_path, path)


def _prune_empty_dirs(start_dir: Path, stop_root: Path) -> None:
    """Remove empty directories walking upward from start_dir, stopping strictly below stop_root."""
    stop_resolved = stop_root.resolve()
    current = start_dir.resolve()
    while current != stop_resolved and str(current).startswith(str(stop_resolved) + "/"):
        try:
            # Remove stray .DS_Store only if it's the sole file left inside an empty sorted subfolder
            entries = list(current.iterdir())
            if not entries:
                current.rmdir()
            else:
                break
        except OSError:
            break
        current = current.parent


def apply_plan(
    plan: list[PlannedMove],
    *,
    inbox_dir: str | Path,
    output_dir: str | Path,
    history_path: str | Path = DEFAULT_HISTORY_PATH,
) -> dict[str, Any]:
    """Execute every planned move with live collision protection and record a batch in history.json."""
    inbox_root = Path(inbox_dir).resolve()
    output_root = Path(output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    now = dt.datetime.now(dt.timezone.utc)
    batch_id = f"batch_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    moves_log: list[dict[str, Any]] = []
    skipped_errors: list[str] = []
    reserved: set[Path] = set()

    for item in plan:
        if not item.source_path.exists():
            continue

        try:
            # Final live collision check right before touching disk
            final_dest, renamed = resolve_collision_path(item.destination_path, reserved)
            final_dest.parent.mkdir(parents=True, exist_ok=True)

            from_archive = item.source_archive is not None
            if from_archive:
                # Copy extracted file from temp staging into sorted_output (original archive untouched in inbox)
                shutil.copy2(str(item.source_path), str(final_dest))
            else:
                shutil.move(str(item.source_path), str(final_dest))
        except Exception as exc:
            skipped_errors.append(f"{item.source_display}: {exc}")
            continue

        item.destination_path = final_dest
        item.target_filename = final_dest.name
        if renamed:
            item.collision_renamed = True

        moves_log.append(
            {
                "source": str(item.source_path.resolve()),
                "source_display": item.source_display,
                "destination": str(final_dest.resolve()),
                "action": item.action,
                "target_folder": item.target_folder,
                "target_filename": final_dest.name,
                "confidence": item.confidence,
                "routing_method": item.routing_method,
                "sha256": item.sha256,
                "from_archive": from_archive,
                "source_archive": str(item.source_archive.resolve()) if item.source_archive else None,
                "collision_renamed": item.collision_renamed,
                "reason": item.reason,
                "has_unknown_face": item.has_unknown_face,
                "detected_people": list(item.detected_people),
                "face_cluster_id": item.face_cluster_id,
            }
        )

    batch_record = {
        "batch_id": batch_id,
        "timestamp_utc": now.isoformat(),
        "inbox_dir": str(inbox_root),
        "output_dir": str(output_root),
        "file_count": len(moves_log),
        "undone": False,
        "undone_at_utc": None,
        "moves": moves_log,
    }

    if moves_log:
        history = load_history(history_path)
        history["batches"].append(batch_record)
        save_history(history, history_path)

    return batch_record


def retarget_applied_move(
    *,
    batch_id: str,
    current_destination: str | Path,
    new_target_folder: str,
    new_filename: str,
    people_names: Optional[list[str]] = None,
    history_path: str | Path = DEFAULT_HISTORY_PATH,
) -> Optional[dict[str, Any]]:
    """Relocate an already-applied file into a newly named person's folder and update history.json cleanly."""
    cur_path = Path(current_destination).resolve()
    history = load_history(history_path)
    target_batch: Optional[dict[str, Any]] = None
    target_move: Optional[dict[str, Any]] = None
    for b in reversed(history.get("batches") or []):
        if b.get("batch_id") == batch_id:
            target_batch = b
            for m in b.get("moves") or []:
                if Path(m.get("destination", "")).resolve() == cur_path:
                    target_move = m
                    break
            break

    if target_batch is None or target_move is None or not cur_path.exists():
        return None

    output_root = Path(target_batch["output_dir"]).resolve()
    desired_dest = output_root / new_target_folder / Path(new_filename).name
    if desired_dest.resolve() != cur_path:
        final_dest, _ = resolve_collision_path(desired_dest, set())
        final_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cur_path), str(final_dest))
        _prune_empty_dirs(cur_path.parent, output_root)
    else:
        final_dest = cur_path

    target_move["destination"] = str(final_dest.resolve())
    target_move["target_folder"] = new_target_folder
    target_move["target_filename"] = final_dest.name
    target_move["has_unknown_face"] = False
    if people_names is not None:
        target_move["detected_people"] = list(people_names)
    save_history(history, history_path)
    return target_move


def undo_latest_batch(
    *,
    history_path: str | Path = DEFAULT_HISTORY_PATH,
    batch_id: Optional[str] = None,
) -> dict[str, Any]:
    """Reverse the latest non-undone batch (or specified batch_id) recorded in history.json."""
    history = load_history(history_path)
    batches = history.get("batches") or []

    target_batch: Optional[dict[str, Any]] = None
    for batch in reversed(batches):
        if batch_id:
            if batch.get("batch_id") == batch_id:
                target_batch = batch
                break
        elif not batch.get("undone", False):
            target_batch = batch
            break

    if target_batch is None:
        return {
            "status": "nothing_to_undo",
            "batch_id": batch_id,
            "restored": 0,
            "skipped": 0,
            "errors": [],
        }

    if target_batch.get("undone", False):
        return {
            "status": "already_undone",
            "batch_id": target_batch.get("batch_id"),
            "restored": 0,
            "skipped": 0,
            "errors": [],
        }

    output_root = Path(target_batch.get("output_dir", _PROJECT_ROOT / "sorted_output")).resolve()
    restored = 0
    skipped = 0
    errors: list[str] = []

    # Process moves in strict reverse order
    for move in reversed(target_batch.get("moves") or []):
        src = Path(move["source"])
        dst = Path(move["destination"])
        from_archive = bool(move.get("from_archive", False))

        if not dst.exists():
            skipped += 1
            errors.append(f"Missing destination file (already moved/deleted?): {dst}")
            continue

        try:
            if from_archive:
                # Extracted copy in sorted_output -> remove cleanly (original archive still in inbox)
                dst.unlink()
            else:
                src.parent.mkdir(parents=True, exist_ok=True)
                restore_target = src
                if restore_target.exists():
                    # Never silently overwrite a newly created file at the original path
                    restore_target, _ = resolve_collision_path(src)
                shutil.move(str(dst), str(restore_target))
            _prune_empty_dirs(dst.parent, output_root)
            restored += 1
        except Exception as exc:
            skipped += 1
            errors.append(f"Failed to restore {dst.name}: {exc}")

    target_batch["undone"] = True
    target_batch["undone_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    save_history(history, history_path)

    return {
        "status": "undone",
        "batch_id": target_batch["batch_id"],
        "restored": restored,
        "skipped": skipped,
        "errors": errors,
    }


# ==================== RICH CLI DISPLAY ====================


def render_plan_table(
    plan: list[PlannedMove],
    *,
    inbox_dir: Path,
    output_dir: Path,
    elapsed_sec: float,
    applied_batch_id: Optional[str] = None,
    console: Optional[Console] = None,
) -> None:
    """Render a clean Rich preview/results table."""
    out = console or Console()
    mode_label = (
        f"Applied Batch ({applied_batch_id})"
        if applied_batch_id
        else "Dry-Run Preview (No Files Moved)"
    )

    table = Table(
        title=f"Smart Folder Organizer — {mode_label}",
        show_lines=True,
        header_style="bold cyan",
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Original File", style="white", overflow="fold")
    table.add_column("Action", justify="center", width=10)
    table.add_column("Folder", style="green", overflow="fold")
    table.add_column("Filename", style="bold white", overflow="fold")
    table.add_column("Conf", justify="right", width=5)
    table.add_column("Route", style="magenta", width=12)
    table.add_column("Reason", style="dim", overflow="fold")

    move_count = 0
    review_count = 0
    dup_count = 0
    redundant_count = 0
    collision_count = 0

    for idx, item in enumerate(plan, start=1):
        if item.action == "MOVE":
            action_badge = "[bold green]MOVE[/bold green]"
            move_count += 1
        elif item.action == "REVIEW":
            action_badge = "[bold yellow]REVIEW[/bold yellow]"
            review_count += 1
        elif item.action == "REDUNDANT":
            action_badge = "[bold magenta]REDUNDANT[/bold magenta]"
            redundant_count += 1
        else:
            action_badge = "[bold blue]DUPLICATE[/bold blue]"
            dup_count += 1

        if item.collision_renamed:
            collision_count += 1

        conf_color = "green" if item.confidence >= 75 else "yellow" if item.confidence > 0 else "red"
        conf_str = f"[{conf_color}]{item.confidence}%[/{conf_color}]"
        short_reason = item.reason if len(item.reason) <= 95 else item.reason[:92] + "..."

        table.add_row(
            str(idx),
            item.source_display,
            action_badge,
            item.target_folder,
            item.target_filename,
            conf_str,
            item.routing_method,
            short_reason,
        )

    out.print(table)
    footer = (
        f"[bold green]APPLIED {len(plan)} moves in batch {applied_batch_id}. Run `--undo` anytime to reverse.[/bold green]"
        if applied_batch_id
        else "[bold cyan]DRY-RUN COMPLETE — 0 files were moved, renamed, or deleted.[/bold cyan]"
    )
    summary = (
        f"[bold]Inbox:[/bold] {inbox_dir}   |   [bold]Output:[/bold] {output_dir}\n"
        f"[bold]Total:[/bold] {len(plan)}   "
        f"([green]MOVE: {move_count}[/green], [yellow]REVIEW: {review_count}[/yellow], "
        f"[magenta]POSSIBLY REDUNDANT: {redundant_count}[/magenta], "
        f"[blue]DUPLICATE: {dup_count}[/blue], [cyan]Collisions Renamed: {collision_count}[/cyan])   "
        f"|   [bold]Time:[/bold] {elapsed_sec:.1f}s\n"
        f"{footer}"
    )
    out.print(Panel(summary, title="Summary", border_style="green" if applied_batch_id else "cyan"))


def render_history_table(history_path: Path, console: Optional[Console] = None) -> None:
    """Display recorded transaction batches from history.json."""
    out = console or Console()
    history = load_history(history_path)
    batches = history.get("batches") or []
    if not batches:
        out.print(f"[yellow]No batches logged yet in {history_path}.[/yellow]")
        return

    table = Table(title=f"Transaction History ({history_path.name})", show_lines=True, header_style="bold cyan")
    table.add_column("Batch ID", style="bold white")
    table.add_column("Timestamp (UTC)", style="dim")
    table.add_column("Files", justify="right")
    table.add_column("Status", justify="center")
    for b in reversed(batches):
        status = "[dim]UNDONE[/dim]" if b.get("undone") else "[bold green]ACTIVE[/bold green]"
        table.add_row(
            str(b.get("batch_id", "")),
            str(b.get("timestamp_utc", ""))[:19],
            str(b.get("file_count", 0)),
            status,
        )
    out.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smart Folder Organizer — preview (--dry-run), apply (--apply), or reverse (--undo) file sorting."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview proposed moves without touching any files (default mode).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Apply planned moves with collision protection and log batch to history.json.",
    )
    mode_group.add_argument(
        "--undo",
        action="store_true",
        help="Reverse the latest applied batch from history.json.",
    )
    mode_group.add_argument(
        "--history",
        action="store_true",
        help="Show all recorded batches in history.json.",
    )
    parser.add_argument("--batch-id", default=None, help="Specific batch_id to reverse with --undo")
    parser.add_argument("--history-file", default=str(DEFAULT_HISTORY_PATH), help="Path to history.json")
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Path to rules.yaml")
    parser.add_argument("--inbox", default=None, help="Override inbox directory from rules.yaml")
    parser.add_argument("--output", default=None, help="Override output directory from rules.yaml")
    parser.add_argument("--backend", choices=["gemini", "ollama"], default=DEFAULT_BACKEND, help="AI backend")
    parser.add_argument("--model", default=None, help="Override model name for selected backend")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N discovered files")
    parser.add_argument("--no-vision", action="store_true", help="Skip local Ollama VLM")
    args = parser.parse_args()

    console = Console()
    history_path = Path(args.history_file)

    if args.history:
        render_history_table(history_path, console=console)
        return 0

    if args.undo:
        result = undo_latest_batch(history_path=history_path, batch_id=args.batch_id)
        if result["status"] == "nothing_to_undo":
            console.print("[yellow]Nothing to undo — no active batches found in history.json.[/yellow]")
            return 0
        if result["status"] == "already_undone":
            console.print(f"[yellow]Batch {result['batch_id']} was already undone.[/yellow]")
            return 0
        msg = (
            f"[bold green]UNDONE batch {result['batch_id']}[/bold green]\n"
            f"Restored: [bold]{result['restored']}[/bold]   |   Skipped: [bold]{result['skipped']}[/bold]"
        )
        if result["errors"]:
            msg += "\n[red]Warnings:[/red]\n" + "\n".join(f"- {e}" for e in result["errors"])
        console.print(Panel(msg, title="Undo Complete", border_style="green"))
        return 0

    rules = load_rules(args.rules)
    paths_cfg = rules.get("paths") or {}
    inbox_dir = Path(args.inbox) if args.inbox else (_PROJECT_ROOT / paths_cfg.get("inbox", "test_inbox"))
    output_dir = Path(args.output) if args.output else (_PROJECT_ROOT / paths_cfg.get("output", "sorted_output"))

    mode_str = "APPLY" if args.apply else "dry-run"
    chosen_model = args.model or (DEFAULT_GEMINI_MODEL if args.backend == "gemini" else DEFAULT_OLLAMA_MODEL)
    console.print(f"[dim]Scanning {inbox_dir} ({mode_str} mode, backend={args.backend}, model={chosen_model})...[/dim]")
    t0 = time.perf_counter()
    plan = plan_moves(
        inbox_dir,
        output_dir,
        rules=rules,
        backend=args.backend,
        model=chosen_model,
        enable_vision=not args.no_vision,
        limit=args.limit,
    )

    if not plan:
        console.print(f"[yellow]No files found in {inbox_dir}.[/yellow]")
        return 0

    applied_batch_id: Optional[str] = None
    if args.apply:
        batch = apply_plan(
            plan,
            inbox_dir=inbox_dir,
            output_dir=output_dir,
            history_path=history_path,
        )
        applied_batch_id = batch["batch_id"]

    elapsed = time.perf_counter() - t0
    render_plan_table(
        plan,
        inbox_dir=inbox_dir,
        output_dir=output_dir,
        elapsed_sec=elapsed,
        applied_batch_id=applied_batch_id,
        console=console,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
