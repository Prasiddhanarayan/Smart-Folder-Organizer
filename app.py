"""Smart Folder Organizer — Minimalist Local Web App.

Launch via `Smart Folder Organizer.command` on your Desktop
or run `.venv/bin/streamlit run app.py` and open http://localhost:8501.
"""

from __future__ import annotations

import html as _html
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import pypdfium2 as pdfium
import streamlit as st
import yaml
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import (
    BackendType,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    is_gemini_configured,
)
from src.extract_image import IMAGE_EXTENSIONS
from src.face_memory import (
    DEFAULT_REFERENCE_FACES_DIR,
    delete_reference_person,
    list_known_people,
    parse_people_input,
    resolve_folder_for_people,
    save_reference_face,
)
from src.models import (
    DEFAULT_USER_CONTEXT_PATH,
    build_clean_filename,
    extract_valid_folders,
    load_user_context,
    normalize_date_str,
)
from src.organizer import (
    DEFAULT_HISTORY_PATH,
    MIN_UNKNOWN_FACE_PHOTOS_TO_ASK,
    PlannedMove,
    apply_plan,
    discover_inbox_files,
    load_history,
    plan_moves,
    retarget_applied_move,
    save_history,
    undo_latest_batch,
)
from src.reader import DEFAULT_RULES_PATH, load_rules

st.set_page_config(
    page_title="Smart Folder Organizer",
    page_icon="○",
    layout="wide",
    initial_sidebar_state="expanded",
)

MINIMAL_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

  html, body, [class*="css"], .stApp, button, input, select, textarea {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    color: #2B2228;
  }

  /* Soft blush-ivory canvas & comfortable breathing room */
  .stApp {
    background-color: #FAF7F9;
  }
  .block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1080px;
  }

  /* Whisper dusty-mauve sidebar */
  section[data-testid="stSidebar"] {
    background-color: #F3EDF1;
    border-right: 1px solid #E8DFE5;
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
  }

  /* Hide noisy default Streamlit chrome including the Deploy button */
  #MainMenu, footer,
  [data-testid="stAppDeployButton"],
  .stDeployButton,
  [data-testid="stToolbar"] {
    display: none !important;
    visibility: hidden !important;
  }
  header[data-testid="stHeader"] { background: transparent; }

  /* Smooth editorial header typography */
  .sfo-title {
    font-size: 1.85rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #2B2228;
    margin: 0;
  }
  .sfo-subtitle {
    font-size: 0.92rem;
    color: #7A6D75;
    margin-top: 0.3rem;
    margin-bottom: 1.5rem;
  }
  .sfo-path-pill {
    display: inline-block;
    background: #F2EBF0;
    color: #53424C;
    padding: 0.16rem 0.6rem;
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 500;
  }

  /* Quiet status pill */
  .sfo-status {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    color: #564850;
    padding: 0.38rem 0.7rem;
    border-radius: 9px;
    background: #FFFFFF;
    border: 1px solid #E8DFE5;
    margin-top: 0.35rem;
    margin-bottom: 0.5rem;
  }
  .dot-ok { width: 8px; height: 8px; border-radius: 50%; background: #8E6478; display: inline-block; }
  .dot-warn { width: 8px; height: 8px; border-radius: 50%; background: #C88A4B; display: inline-block; }

  /* Soft stat cards */
  .sfo-stats {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.5rem;
  }
  .sfo-stat-card {
    background: #FFFFFF;
    border: 1px solid #EBE2E7;
    border-radius: 14px;
    padding: 0.95rem 1.2rem;
    box-shadow: 0 1px 2px rgba(74, 46, 61, 0.03);
  }
  .sfo-stat-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8D7E87;
    margin-bottom: 0.28rem;
  }
  .sfo-stat-value {
    font-size: 1.55rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #2B2228;
  }

  /* Soft pastel mauve badges */
  .sfo-badge {
    display: inline-block;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 500;
    letter-spacing: 0.015em;
  }
  .badge-move { background: #F2E7EE; color: #6E4559; }
  .badge-review { background: #FBF1E2; color: #8A5C22; }
  .badge-dup { background: #ECEEF8; color: #4A547B; }
  .badge-redundant { background: #F8EEF9; color: #784883; }
  .badge-route { background: #F4EFF2; color: #6D5F67; margin-left: 0.35rem; }

  /* Soft card containers */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #EBE2E7 !important;
    border-radius: 14px !important;
    padding: 0.4rem 0.55rem;
    box-shadow: 0 1px 2px rgba(74, 46, 61, 0.025);
  }

  /* Refined mauve buttons */
  .stButton > button {
    border-radius: 10px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.52rem 1.05rem !important;
    border: 1px solid #E2D6DD !important;
    background-color: #FFFFFF !important;
    color: #3C2E36 !important;
    transition: all 0.16s ease;
  }
  .stButton > button:hover {
    border-color: #C7B2BE !important;
    background-color: #F7F1F5 !important;
  }
  .stButton > button[kind="primary"] {
    background-color: #8E6478 !important;
    border-color: #8E6478 !important;
    color: #FFFFFF !important;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: #7B5467 !important;
    border-color: #7B5467 !important;
  }

  /* Smooth mauve progress bar */
  div[data-testid="stProgress"] > div > div > div > div {
    background-color: #8E6478 !important;
  }

  /* Minimalist mauve tabs */
  .stTabs [data-baseweb="tab-list"] {
    gap: 1.3rem;
    border-bottom: 1px solid #EBE2E7;
  }
  .stTabs [data-baseweb="tab"] {
    padding: 0.55rem 0.2rem;
    color: #8D7E87;
    font-weight: 500;
    font-size: 0.91rem;
  }
  .stTabs [aria-selected="true"] {
    color: #5E3B4D !important;
    border-bottom-color: #8E6478 !important;
  }
  .stTabs [data-baseweb="tab-highlight"] {
    background-color: #8E6478 !important;
  }

  .sfo-undo-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #F6EFF3;
    border: 1px solid #E6D8E0;
    border-radius: 11px;
    padding: 0.65rem 1rem;
    margin-top: 0.6rem;
    margin-bottom: 0.8rem;
    font-size: 0.86rem;
    color: #4A3842;
  }

  /* Subtle file type tile */
  .sfo-file-tile {
    width: 72px;
    height: 72px;
    border-radius: 11px;
    background: #F5EEF2;
    border: 1px solid #E8DCE3;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.76rem;
    font-weight: 600;
    color: #6B4D5C;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  /* Live sorting flow animation card */
  .sfo-anim-card {
    background: linear-gradient(180deg, #FFFFFF 0%, #FDFBFC 100%);
    border: 1px solid #EBE2E7;
    border-radius: 18px;
    padding: 1.05rem 1.25rem 0.85rem 1.25rem;
    margin: 0.65rem 0 0.9rem 0;
    box-shadow: 0 4px 18px rgba(110, 69, 89, 0.065);
  }
  .sfo-anim-footer {
    text-align: center;
    font-size: 0.78rem;
    color: #826E79;
    margin-top: 0.25rem;
    letter-spacing: 0.005em;
  }
  .sfo-anim-footer strong {
    color: #5E3B4D;
    font-weight: 600;
  }
  @keyframes sfoPulseFolder {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.028); }
  }
  @keyframes sfoSheetLift {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
  }
  @keyframes sfoDashFlow {
    to { stroke-dashoffset: -30; }
  }
  @keyframes sfoSpinSlow {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
  }
  @keyframes sfoAuraPulse {
    0%, 100% { opacity: 0.35; transform: scale(0.95); }
    50% { opacity: 0.78; transform: scale(1.12); }
  }
  @keyframes sfoTargetGlow {
    0%, 100% { fill: #FAF5F8; stroke: #E3D4DD; }
    50% { fill: #F1E4EC; stroke: #8E6478; }
  }
  .sfo-source-box {
    transform-box: fill-box;
    transform-origin: center;
    animation: sfoPulseFolder 2.8s ease-in-out infinite;
  }
  .sfo-sheet-1 { animation: sfoSheetLift 2.2s ease-in-out infinite 0.0s; }
  .sfo-sheet-2 { animation: sfoSheetLift 2.2s ease-in-out infinite 0.45s; }
  .sfo-flow-line {
    fill: none;
    stroke: #DECBD6;
    stroke-width: 1.65;
    stroke-dasharray: 5 5;
    animation: sfoDashFlow 1.3s linear infinite;
  }
  .sfo-ai-orbit {
    transform-box: fill-box;
    transform-origin: center;
    animation: sfoSpinSlow 14s linear infinite;
  }
  .sfo-ai-aura {
    transform-box: fill-box;
    transform-origin: center;
    animation: sfoAuraPulse 2.4s ease-in-out infinite;
  }
  .sfo-target-0 { animation: sfoTargetGlow 2.7s ease-in-out infinite 0.00s; }
  .sfo-target-1 { animation: sfoTargetGlow 2.7s ease-in-out infinite 0.45s; }
  .sfo-target-2 { animation: sfoTargetGlow 2.7s ease-in-out infinite 0.90s; }
  .sfo-target-3 { animation: sfoTargetGlow 2.7s ease-in-out infinite 1.35s; }
  .sfo-target-4 { animation: sfoTargetGlow 2.7s ease-in-out infinite 1.80s; }
  .sfo-target-5 { animation: sfoTargetGlow 2.7s ease-in-out infinite 2.25s; }
  .sfo-picker-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #8D7C86;
    margin-bottom: 0.25rem;
  }
  .sfo-face-banner {
    background: linear-gradient(135deg, #F8F1F5 0%, #F2E7EE 100%);
    border: 1px solid #DFCCD7;
    border-radius: 14px;
    padding: 0.85rem 1.15rem;
    margin: 0.75rem 0 0.65rem 0;
  }
  .sfo-face-banner-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: #4D2F3F;
    margin-bottom: 0.15rem;
  }
  .sfo-face-banner-sub {
    font-size: 0.82rem;
    color: #745E6B;
  }
</style>
"""


def _extract_top_level_folders(valid_folders_map: dict[str, dict[str, Any]]) -> list[str]:
    """Return ordered unique top-level destination folder names from rules.yaml (excluding Needs_Review)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for folder_path in valid_folders_map.keys():
        top = folder_path.split("/")[0].strip()
        if not top or top == "Needs_Review" or top in seen:
            continue
        seen.add(top)
        ordered.append(top)
    return ordered


def render_sorting_animation_html(
    source_dir: Path,
    dest_dir: Path,
    target_folders: list[str],
    file_count: int = 0,
) -> str:
    """Return a polished soft-Mauve SVG animation with actual source folder on left and actual rule folders on right."""
    src_name = _html.escape((source_dir.name or str(source_dir))[:22])
    src_parent = _html.escape((source_dir.parent.name or "")[:22])
    dest_name = _html.escape((dest_dir.name or str(dest_dir))[:26])
    count_label = f"{file_count} file{'s' if file_count != 1 else ''}" if file_count > 0 else "Sorting..."

    primary_targets = target_folders[:6] or [
        "Education Docs",
        "Job Docs",
        "IDs",
        "Mixed Receipts",
        "Tickets & Travel",
        "Images",
    ]
    extra_targets = target_folders[6:]

    y_coords = [26, 70, 114, 158, 202, 246][: len(primary_targets)]
    chip_tags = ["PDF", "DOC", "ID", "RCP", "TKT", "IMG"]
    chip_colors = ["#8E6478", "#7E566A", "#9E7287", "#8B6075", "#A67C90", "#765063"]

    defs_paths: list[str] = []
    flow_uses: list[str] = []
    gliding_cards: list[str] = []
    target_nodes: list[str] = []

    for idx, (folder_name, y_mid) in enumerate(zip(primary_targets, y_coords)):
        pid = f"sfo-track-{idx}"
        safe_fname = _html.escape(folder_name[:22])
        ctrl_x2 = 435 if idx in (0, len(primary_targets) - 1) else 448
        defs_paths.append(
            f'<path id="{pid}" d="M 206 136 C 296 136, 332 136, 386 136 C {ctrl_x2} 136, 466 {y_mid}, 564 {y_mid}" />'
        )
        flow_uses.append(f'<use href="#{pid}" class="sfo-flow-line" />')

        begin_sec = round(idx * 0.45, 2)
        tag = chip_tags[idx % len(chip_tags)]
        accent = chip_colors[idx % len(chip_colors)]
        gliding_cards.append(
            "<g opacity=\"0.96\">"
            '<rect x="-15" y="-11" width="30" height="22" rx="5" fill="#FFFFFF" stroke="#D9C4D0" stroke-width="1.2" filter="url(#sfo-shadow)" />'
            f'<rect x="-15" y="-11" width="30" height="6" rx="3" fill="{accent}" />'
            f'<text x="0" y="6" text-anchor="middle" font-size="6.8" font-weight="700" fill="#5D3D4E">{tag}</text>'
            f'<animateMotion dur="2.7s" repeatCount="indefinite" begin="{begin_sec}s" calcMode="spline" keyTimes="0;0.45;1" keySplines="0.4 0 0.2 1;0.4 0 0.2 1">'
            f'<mpath href="#{pid}" />'
            "</animateMotion>"
            "</g>"
        )

        top_y = y_mid - 16
        target_nodes.append(
            "<g>"
            f'<path d="M 570 {top_y} h 36 l 6 5 h 168 a 7 7 0 0 1 7 7 v 15 a 7 7 0 0 1 -7 7 H 570 a 7 7 0 0 1 -7 -7 v -20 a 7 7 0 0 1 7 -7 z" stroke-width="1.35" class="sfo-target-{idx % 6}" />'
            f'<circle cx="578" cy="{y_mid + 2}" r="3.4" fill="{accent}" />'
            f'<text x="590" y="{y_mid + 6}" font-size="11.5" font-weight="500" fill="#33242C">{safe_fname}</text>'
            "</g>"
        )

    extra_html = ""
    if extra_targets:
        extra_str = _html.escape(", ".join(extra_targets[:6]))
        extra_html = f" &nbsp;·&nbsp; + {extra_str}"

    svg = (
        '<div class="sfo-anim-card">'
        '<svg viewBox="0 0 810 272" width="100%" height="252" xmlns="http://www.w3.org/2000/svg">'
        "<defs>"
        '<linearGradient id="sfo-src-grad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#F6ECF2" />'
        '<stop offset="100%" stop-color="#EADAE3" />'
        "</linearGradient>"
        '<radialGradient id="sfo-ai-glow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#8E6478" stop-opacity="0.28" />'
        '<stop offset="100%" stop-color="#8E6478" stop-opacity="0" />'
        "</radialGradient>"
        '<filter id="sfo-shadow" x="-20%" y="-20%" width="140%" height="140%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="2" flood-color="#5E3B4D" flood-opacity="0.14" />'
        "</filter>"
        + "".join(defs_paths)
        + "</defs>"
        + "".join(flow_uses)
        + '<circle cx="386" cy="136" r="44" fill="url(#sfo-ai-glow)" class="sfo-ai-aura" />'
        + '<circle cx="386" cy="136" r="30" fill="none" stroke="#C9AEBD" stroke-width="1.4" stroke-dasharray="4 5" class="sfo-ai-orbit" />'
        + '<circle cx="386" cy="136" r="22" fill="#8E6478" filter="url(#sfo-shadow)" />'
        + '<text x="386" y="140" text-anchor="middle" font-size="11.5" font-weight="600" fill="#FFFFFF">✦ AI</text>'
        + "".join(gliding_cards)
        + '<g class="sfo-source-box">'
        + '<path d="M 32 82 h 52 l 11 11 h 98 a 11 11 0 0 1 11 11 v 14 H 21 v -25 a 11 11 0 0 1 11 -11 z" fill="#DFC9D5" stroke="#B695A7" stroke-width="1.4" />'
        + '<rect x="44" y="88" width="128" height="24" rx="4" fill="#FFFFFF" stroke="#E4D6DE" stroke-width="1.1" class="sfo-sheet-1" />'
        + '<rect x="54" y="94" width="116" height="24" rx="4" fill="#FCF9FB" stroke="#E4D6DE" stroke-width="1.1" class="sfo-sheet-2" />'
        + '<path d="M 21 106 h 183 a 10 10 0 0 1 10 10 v 52 a 12 12 0 0 1 -12 12 H 33 a 12 12 0 0 1 -12 -12 z" fill="url(#sfo-src-grad)" stroke="#8E6478" stroke-width="1.7" filter="url(#sfo-shadow)" />'
        + f'<text x="117" y="128" text-anchor="middle" font-size="9.5" font-weight="500" fill="#7D6271">{src_parent}</text>'
        + f'<text x="117" y="146" text-anchor="middle" font-size="12.5" font-weight="600" fill="#3D2432">{src_name}</text>'
        + '<rect x="78" y="154" width="78" height="17" rx="8.5" fill="#FFFFFF" fill-opacity="0.78" />'
        + f'<text x="117" y="166" text-anchor="middle" font-size="9.2" font-weight="600" fill="#6E4559">{count_label}</text>'
        + "</g>"
        + "<g>"
        + "".join(target_nodes)
        + "</g>"
        + "</svg>"
        + f'<div class="sfo-anim-footer">From <strong>{src_name}</strong> &nbsp;→&nbsp; Sorting into <strong>{dest_name}</strong>{extra_html}</div>'
        + "</div>"
    )
    return svg


def _pick_folder_native(prompt: str, initial_dir: Optional[Path] = None) -> tuple[Optional[str], Optional[str]]:
    """Open native macOS folder chooser dialog directly (no Finder Apple Events permission needed)."""
    if sys.platform != "darwin":
        return None, "Native folder picker is only available on macOS."
    safe_prompt = prompt.replace('"', '\\"')
    if initial_dir and initial_dir.exists() and initial_dir.is_dir():
        safe_init = str(initial_dir).replace('"', '\\"')
        choose_cmd = (
            f'POSIX path of (choose folder with prompt "{safe_prompt}" '
            f'default location (POSIX file "{safe_init}"))'
        )
    else:
        choose_cmd = f'POSIX path of (choose folder with prompt "{safe_prompt}")'
    try:
        proc = subprocess.run(
            ["osascript", "-e", "activate", "-e", choose_cmd],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().rstrip("/") or "/", None
        err = (proc.stderr or "").strip()
        if "user canceled" in err.lower() or "-128" in err:
            return None, None
        return None, err or "Could not open folder picker."
    except Exception as exc:
        return None, str(exc)


def check_ollama_status() -> tuple[bool, list[str]]:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


def save_gemini_key_to_env(api_key: str) -> None:
    cleaned = api_key.strip()
    if not cleaned:
        return
    env_path = PROJECT_ROOT / ".env"
    existing_lines: list[str] = []
    if env_path.exists():
        existing_lines = [
            line
            for line in env_path.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("GEMINI_API_KEY=")
        ]
    existing_lines.append(f"GEMINI_API_KEY={cleaned}")
    env_path.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")
    os.environ["GEMINI_API_KEY"] = cleaned


@st.cache_data(show_spinner=False, max_entries=128)
def render_thumbnail_bytes(file_path_str: str, mtime: float) -> Optional[bytes]:
    del mtime
    path = Path(file_path_str)
    if not path.exists() or not path.is_file():
        return None
    suffix = path.suffix.lower()
    try:
        if suffix in IMAGE_EXTENSIONS:
            with Image.open(path) as img:
                thumb = ImageOps.exif_transpose(img).convert("RGB")
                thumb.thumbnail((160, 160), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                thumb.save(buf, format="PNG")
                return buf.getvalue()
        if suffix == ".pdf":
            doc = pdfium.PdfDocument(str(path))
            try:
                if len(doc) == 0:
                    return None
                page = doc[0]
                try:
                    pil_img = page.render(scale=0.45).to_pil().convert("RGB")
                finally:
                    page.close()
                pil_img.thumbnail((160, 160), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                return buf.getvalue()
            finally:
                doc.close()
    except Exception:
        return None
    return None


def _badge_html(action: str, conf: int, route: str) -> str:
    if action == "DUPLICATE":
        main_badge = '<span class="sfo-badge badge-dup">Duplicate · SHA-256</span>'
    elif action == "REDUNDANT":
        main_badge = '<span class="sfo-badge badge-redundant">Possibly Redundant</span>'
    elif action == "REVIEW" or conf < 75:
        main_badge = f'<span class="sfo-badge badge-review">Review · {conf}%</span>'
    else:
        main_badge = f'<span class="sfo-badge badge-move">Move · {conf}%</span>'
    return f'{main_badge}<span class="sfo-badge badge-route">{route}</span>'


def _format_short_path(path_str: str) -> str:
    p = Path(path_str).expanduser()
    try:
        rel = p.relative_to(Path.home())
        return f"~/{rel}"
    except ValueError:
        return str(p)


def _rename_image_for_people(current_filename: str, people_names: list[str]) -> str:
    """Incorporate identified person name(s) cleanly into a 4-word-max image filename."""
    import re as _re

    p = Path(current_filename)
    ext = p.suffix.lower() or ".jpg"
    stem = p.stem

    date_str = "0000-00-00"
    m_date = _re.search(r"((?:19|20)\d{2}(?:-\d{2}(?:-\d{2})?)?)$", stem)
    if m_date:
        date_str = normalize_date_str(m_date.group(1))
        stem = stem[: m_date.start()].rstrip("_- ")

    # Drop generic filler words like Unknown / Person / Face / Portrait if we now know who it is
    clean_words = [
        w
        for w in _re.split(r"[_\-\s]+", stem)
        if w and w.lower() not in {"unknown", "unidentified", "stranger", "person", "face", "image", "photo"}
    ]
    people_words = [w for name in people_names for w in name.split() if w]
    existing_low = {w.lower() for w in people_words}
    tail_words = [w for w in clean_words if w.lower() not in existing_low]
    if not tail_words:
        tail_words = ["Photo"]
    combined = "_".join(people_words + tail_words)
    return build_clean_filename(
        doc_name=combined,
        date_str=date_str,
        extension=ext,
        is_image_category=True,
    )


def _collect_managed_output_files(
    output_dir: Path, valid_folders_map: dict[str, dict[str, Any]], duplicates_folder: str
) -> dict[str, list[Path]]:
    managed_roots = sorted({f.split("/")[0] for f in valid_folders_map.keys()} | {duplicates_folder})
    grouped: dict[str, list[Path]] = {}
    if not output_dir.exists():
        return grouped
    for root_name in managed_roots:
        root_path = output_dir / root_name
        if not root_path.exists() or not root_path.is_dir():
            continue
        for f in discover_inbox_files(root_path):
            rel_parent = str(f.parent.relative_to(output_dir))
            grouped.setdefault(rel_parent, []).append(f)
    return grouped


def main() -> None:
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

    rules = load_rules(DEFAULT_RULES_PATH)
    valid_folders_map = extract_valid_folders(rules)
    all_folder_options = sorted(valid_folders_map.keys())
    paths_cfg = rules.get("paths") or {}
    duplicates_folder = str(paths_cfg.get("duplicates_folder", "_Duplicates_Removed"))
    if duplicates_folder not in all_folder_options:
        all_folder_options.append(duplicates_folder)

    top_level_folders = _extract_top_level_folders(valid_folders_map)
    default_dest = str(Path.home() / "Desktop")
    if "source_dir" not in st.session_state:
        st.session_state["source_dir"] = ""
    if "dest_dir" not in st.session_state:
        st.session_state["dest_dir"] = default_dest

    # ==================== MINIMAL SIDEBAR ====================
    with st.sidebar:
        st.markdown("### AI Engine")

        gemini_ready = is_gemini_configured()
        ollama_online, available_models = check_ollama_status()

        backend_labels = {
            "gemini": "Gemini Flash (Fast)",
            "ollama": "Local Ollama (Offline)",
        }
        selected_backend: BackendType = st.radio(
            "Engine",
            options=["gemini", "ollama"],
            index=0 if gemini_ready else 1,
            format_func=lambda k: backend_labels[k],
            label_visibility="collapsed",
        )

        if selected_backend == "gemini":
            if gemini_ready:
                st.markdown(
                    '<div class="sfo-status"><span class="dot-ok"></span>Gemini API connected</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="sfo-status"><span class="dot-warn"></span>Add Gemini API key below</div>',
                    unsafe_allow_html=True,
                )
                new_key = st.text_input("API Key", type="password", placeholder="AIza...")
                if st.button("Save Key", width="stretch") and new_key.strip():
                    save_gemini_key_to_env(new_key)
                    st.rerun()
        else:
            if ollama_online:
                st.markdown(
                    '<div class="sfo-status"><span class="dot-ok"></span>Ollama running locally</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="sfo-status"><span class="dot-warn"></span>Ollama not detected</div>',
                    unsafe_allow_html=True,
                )

        # Keep advanced settings neatly tucked away
        with st.expander("Advanced Options", expanded=False):
            if selected_backend == "gemini":
                selected_model = st.selectbox(
                    "Model",
                    options=[DEFAULT_GEMINI_MODEL, "gemini-3.1-flash-lite", "gemini-3.7-flash"],
                    index=0,
                )
                enable_vision = True
                enable_logo_scan = False
            else:
                text_models = [m for m in available_models if "vl" not in m.lower()] or [DEFAULT_OLLAMA_MODEL]
                default_idx = text_models.index(DEFAULT_OLLAMA_MODEL) if DEFAULT_OLLAMA_MODEL in text_models else 0
                selected_model = st.selectbox("Local Model", options=text_models, index=default_idx)
                enable_vision = st.toggle("Local Vision (Images & Scans)", value=True)
                enable_logo_scan = st.toggle("Deep PDF Logo Scan", value=False, disabled=not enable_vision)

            limit_val = st.number_input(
                "Max Files (0 = All)",
                min_value=0,
                max_value=5000,
                value=0,
                step=10,
            )

        with st.expander("Type Folder Paths", expanded=False):
            typed_src = st.text_input("From path", value=st.session_state["source_dir"], placeholder="~/Desktop/MyFolder")
            typed_dst = st.text_input("Into path", value=st.session_state["dest_dir"])
            if st.button("Apply Paths", width="stretch"):
                st.session_state["source_dir"] = str(Path(typed_src).expanduser()) if typed_src.strip() else ""
                st.session_state["dest_dir"] = str(Path(typed_dst).expanduser()) if typed_dst.strip() else default_dest
                st.session_state["current_plan"] = []
                st.rerun()

        st.markdown("---")
        st.caption("Safety: `<75%` → Needs_Review · `_2` collision guard · Full Undo")

    # ==================== CLEAN HEADER ====================
    st.markdown('<h1 class="sfo-title">Smart Folder Organizer</h1>', unsafe_allow_html=True)

    # ==================== SIMPLE BROWSE BAR (NO DROPDOWNS) ====================
    cur_src_str = st.session_state["source_dir"]
    cur_dst_str = st.session_state["dest_dir"]

    p_col1, p_btn1, p_gap, p_col2, p_btn2 = st.columns([3.0, 1.25, 0.25, 2.4, 1.05])
    with p_col1:
        st.markdown('<div class="sfo-picker-label">Folder to organize</div>', unsafe_allow_html=True)
        src_display = _html.escape(_format_short_path(cur_src_str)) if cur_src_str else "No folder selected"
        st.markdown(
            f'<div class="sfo-path-pill" style="display:block; padding:0.54rem 0.8rem; width:100%;">{src_display}</div>',
            unsafe_allow_html=True,
        )
    with p_btn1:
        st.markdown('<div class="sfo-picker-label">&nbsp;</div>', unsafe_allow_html=True)
        if st.button("Browse Folder", type="primary" if not cur_src_str else "secondary", key="browse_src_native", width="stretch"):
            init_p = Path(cur_src_str).expanduser() if cur_src_str else (Path.home() / "Desktop")
            picked, err = _pick_folder_native("Select folder to organize", init_p)
            if picked:
                st.session_state["source_dir"] = picked
                st.session_state["current_plan"] = []
                st.session_state.pop("last_applied_batch", None)
                st.rerun()
            elif err:
                st.session_state["picker_error"] = err

    with p_col2:
        st.markdown('<div class="sfo-picker-label">Organize into</div>', unsafe_allow_html=True)
        dst_display = _html.escape(_format_short_path(cur_dst_str))
        st.markdown(
            f'<div class="sfo-path-pill" style="display:block; padding:0.54rem 0.8rem; width:100%;">{dst_display}</div>',
            unsafe_allow_html=True,
        )
    with p_btn2:
        st.markdown('<div class="sfo-picker-label">&nbsp;</div>', unsafe_allow_html=True)
        if st.button("Change", key="browse_dst_native", width="stretch"):
            picked, err = _pick_folder_native("Select destination folder", Path(cur_dst_str).expanduser())
            if picked:
                st.session_state["dest_dir"] = picked
                st.session_state["current_plan"] = []
                st.rerun()
            elif err:
                st.session_state["picker_error"] = err

    if "picker_error" in st.session_state:
        st.warning(f"Folder picker: {st.session_state.pop('picker_error')}")

    inbox_dir: Optional[Path] = Path(cur_src_str).expanduser() if cur_src_str else None
    output_dir = Path(cur_dst_str).expanduser()

    pending_files = discover_inbox_files(inbox_dir) if (inbox_dir is not None and inbox_dir.exists()) else []
    history = load_history(DEFAULT_HISTORY_PATH)
    active_batches = [b for b in (history.get("batches") or []) if not b.get("undone", False)]
    grouped_output = _collect_managed_output_files(output_dir, valid_folders_map, duplicates_folder)
    total_organized = sum(len(v) for v in grouped_output.values())
    current_plan: list[PlannedMove] = st.session_state.get("current_plan", [])

    # 3 calm stat cards
    st.markdown(
        f"""
        <div class="sfo-stats">
          <div class="sfo-stat-card">
            <div class="sfo-stat-label">Waiting to Sort</div>
            <div class="sfo-stat-value">{len(pending_files)}</div>
          </div>
          <div class="sfo-stat-card">
            <div class="sfo-stat-label">Organized on Target</div>
            <div class="sfo-stat-value">{total_organized}</div>
          </div>
          <div class="sfo-stat-card">
            <div class="sfo-stat-label">Undoable Batches</div>
            <div class="sfo-stat-value">{len(active_batches)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==================== TABS ====================
    tab_organize, tab_output, tab_history, tab_profile, tab_rules = st.tabs(
        [
            "Organize",
            f"Organized ({total_organized})",
            f"History ({len(history.get('batches') or [])})",
            "Profile",
            "Rules",
        ]
    )

    # -------------------- TAB 1: ORGANIZE --------------------
    with tab_organize:
        if inbox_dir is not None and not inbox_dir.exists():
            st.warning(f"Folder not found: `{inbox_dir}`")

        c_now, c_prev, c_approve, c_undo = st.columns([1.5, 1.2, 1.2, 1.0])

        if c_now.button(
            "Organize Everything",
            type="primary",
            disabled=inbox_dir is None,
            width="stretch",
        ):
            if not pending_files:
                st.info(f"No files found in `{inbox_dir.name}`.")
            else:
                scan_count = len(pending_files) if limit_val == 0 else min(int(limit_val), len(pending_files))
                anim_slot = st.empty()
                anim_slot.markdown(
                    render_sorting_animation_html(inbox_dir, output_dir, top_level_folders, scan_count),
                    unsafe_allow_html=True,
                )
                progress_bar = st.progress(0.0, text=f"Organizing {scan_count} file(s)...")

                def _on_progress_now(frac: float, msg: str) -> None:
                    progress_bar.progress(max(0.0, min(1.0, frac)), text=msg)

                t0 = time.perf_counter()
                plan = plan_moves(
                    inbox_dir,
                    output_dir,
                    rules=rules,
                    backend=selected_backend,
                    model=selected_model,
                    enable_vision=enable_vision,
                    enable_logo_scan=enable_logo_scan,
                    limit=None if limit_val == 0 else int(limit_val),
                    progress_callback=_on_progress_now,
                )
                batch = apply_plan(
                    plan,
                    inbox_dir=inbox_dir,
                    output_dir=output_dir,
                    history_path=DEFAULT_HISTORY_PATH,
                )
                anim_slot.empty()
                progress_bar.empty()
                elapsed = round(time.perf_counter() - t0, 1)
                st.session_state["flash_success"] = (
                    f"Organized **{batch['file_count']}** file(s) into `{output_dir.name}` in {elapsed}s."
                )
                st.session_state["last_applied_batch"] = batch
                st.session_state["current_plan"] = []
                st.rerun()

        if c_prev.button(
            "Preview First",
            disabled=inbox_dir is None,
            width="stretch",
        ):
            if not pending_files:
                st.info(f"No files found in `{inbox_dir.name}`.")
            else:
                scan_count = len(pending_files) if limit_val == 0 else min(int(limit_val), len(pending_files))
                anim_slot = st.empty()
                anim_slot.markdown(
                    render_sorting_animation_html(inbox_dir, output_dir, top_level_folders, scan_count),
                    unsafe_allow_html=True,
                )
                progress_bar = st.progress(0.0, text=f"Scanning {scan_count} file(s)...")

                def _on_progress_prev(frac: float, msg: str) -> None:
                    progress_bar.progress(max(0.0, min(1.0, frac)), text=msg)

                t0 = time.perf_counter()
                plan = plan_moves(
                    inbox_dir,
                    output_dir,
                    rules=rules,
                    backend=selected_backend,
                    model=selected_model,
                    enable_vision=enable_vision,
                    enable_logo_scan=enable_logo_scan,
                    limit=None if limit_val == 0 else int(limit_val),
                    progress_callback=_on_progress_prev,
                )
                anim_slot.empty()
                progress_bar.empty()
                st.session_state["current_plan"] = plan
                st.session_state["last_scan_sec"] = round(time.perf_counter() - t0, 1)
                st.session_state["plan_version"] = st.session_state.get("plan_version", 0) + 1
                st.rerun()

        latest_active = active_batches[-1] if active_batches else None
        latest_count = int(latest_active.get("file_count", 0)) if latest_active else 0
        undo_label = f"↩ Undo Last ({latest_count})" if latest_active else "↩ Undo Last"

        if c_undo.button(
            undo_label,
            disabled=latest_active is None,
            width="stretch",
            help=(
                f"Restore all {latest_count} file(s) from {latest_active.get('batch_id')} back to their original locations."
                if latest_active
                else "No recent batch to undo."
            ),
        ):
            res = undo_latest_batch(history_path=DEFAULT_HISTORY_PATH)
            if res["status"] == "undone":
                st.session_state["flash_success"] = (
                    f"Restored **{res['restored']}** file(s) back to their original folder."
                )
                st.session_state["current_plan"] = []
                st.session_state.pop("last_applied_batch", None)
                st.rerun()

        if "flash_success" in st.session_state:
            st.success(st.session_state.pop("flash_success"))

        if latest_active and not current_plan:
            u_info, u_btn = st.columns([4.2, 1.3])
            ts_short = str(latest_active.get("timestamp_utc", ""))[:16].replace("T", " ")
            u_info.markdown(
                f'<div class="sfo-undo-bar"><span><strong>Undo available:</strong> '
                f'Last batch moved {latest_count} file(s) ({ts_short} UTC)</span></div>',
                unsafe_allow_html=True,
            )
            with u_btn:
                st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
                if st.button(
                    f"↩ Restore {latest_count} Files",
                    key="contextual_undo_btn",
                    width="stretch",
                ):
                    res = undo_latest_batch(history_path=DEFAULT_HISTORY_PATH)
                    if res["status"] == "undone":
                        st.session_state["flash_success"] = (
                            f"Restored **{res['restored']}** file(s) back to their original folder."
                        )
                        st.session_state["current_plan"] = []
                        st.session_state.pop("last_applied_batch", None)
                        st.rerun()

        face_review_batch = st.session_state.get("last_applied_batch") or latest_active
        if face_review_batch and not current_plan:
            last_b = face_review_batch
            batch_moves = last_b.get("moves") or []
            unknown_applied = [
                (m_idx, m)
                for m_idx, m in enumerate(batch_moves)
                if m.get("has_unknown_face") and Path(m.get("destination", "")).exists()
            ]
            if unknown_applied:
                owner_first = (load_user_context(DEFAULT_USER_CONTEXT_PATH).get("owner") or {}).get(
                    "first_name", "Prasiddha"
                )
                known_names = sorted(set(list(list_known_people(DEFAULT_REFERENCE_FACES_DIR).keys()) + [owner_first, "Apurva"]))

                # Group unrecognized faces by SFace face_cluster_id and only prompt when >2 photos match
                raw_applied_clusters: dict[str, list[tuple[int, dict[str, Any]]]] = {}
                for m_idx, mv in unknown_applied:
                    cid = str(mv.get("face_cluster_id") or f"single_{m_idx}")
                    raw_applied_clusters.setdefault(cid, []).append((m_idx, mv))
                applied_clusters = {
                    cid: grp
                    for cid, grp in raw_applied_clusters.items()
                    if len(grp) >= MIN_UNKNOWN_FACE_PHOTOS_TO_ASK
                }

                if applied_clusters:
                    total_prompt_photos = sum(len(grp) for grp in applied_clusters.values())
                    st.markdown(
                        f'<div class="sfo-face-banner">'
                        f'<div class="sfo-face-banner-title">New face detected ({len(applied_clusters)} person/group · {total_prompt_photos} photo(s)) — Who is this?</div>'
                        f'<div class="sfo-face-banner-sub">Asked when more than 2 photos of the same new person are found (1–2 photos go straight to Friends). Name them once to move all matching photos and remember their face offline.</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                for cid, group_items in applied_clusters.items():
                    rep_idx, rep_mv = group_items[0]
                    rep_path = Path(rep_mv["destination"])
                    cnt = len(group_items)
                    with st.container(border=True):
                        fc1, fc2, fc3 = st.columns([1.25, 2.55, 1.4])
                        sample_paths = [Path(mv["destination"]) for _, mv in group_items[:3]]
                        thumb_cols = fc1.columns(len(sample_paths))
                        for tcol, sp in zip(thumb_cols, sample_paths):
                            try:
                                f_thumb = render_thumbnail_bytes(str(sp), sp.stat().st_mtime)
                            except OSError:
                                f_thumb = None
                            if f_thumb:
                                tcol.image(f_thumb, width=82 if len(sample_paths) > 1 else 105)
                        title_txt = (
                            f"**{cnt} matching photos** (`{rep_mv.get('target_filename', rep_path.name)}` + {cnt - 1} more)"
                            if cnt > 1
                            else f"**{rep_mv.get('target_filename', rep_path.name)}**"
                        )
                        fc2.markdown(title_txt)
                        fc2.caption(f"Currently in `{rep_mv.get('target_folder', '')}` · Known: {', '.join(known_names)}")
                        entered = fc2.text_input(
                            "Person's name",
                            placeholder="e.g. Prasiddha, Apurva, Rohan (comma-separated if multiple)",
                            key=f"applied_face_name_{last_b['batch_id']}_{cid}",
                            label_visibility="collapsed",
                        )
                        folder_mode = fc2.radio(
                            "For a brand-new person, put in:",
                            options=["Own folder (Images/<Name>'s Images)", "Friends folder (Images/Prasiddha's Friends Images)"],
                            horizontal=True,
                            key=f"applied_face_mode_{last_b['batch_id']}_{cid}",
                            label_visibility="collapsed",
                        )
                        with fc3:
                            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
                            btn_label = f"Save & Move All ({cnt})" if cnt > 1 else "Save Face & Move"
                            if st.button(
                                btn_label,
                                type="primary",
                                key=f"applied_face_save_{last_b['batch_id']}_{cid}",
                                width="stretch",
                            ):
                                people = parse_people_input(entered)
                                if not people:
                                    st.warning("Type a name first.")
                                else:
                                    if len(people) == 1:
                                        save_reference_face(people[0], rep_path, ref_dir=DEFAULT_REFERENCE_FACES_DIR)
                                    use_friends = folder_mode.startswith("Friends")
                                    moved_cnt = 0
                                    last_folder = ""
                                    for _, mv in group_items:
                                        cur_p = Path(mv["destination"])
                                        if not cur_p.exists():
                                            continue
                                        # Merge newly named person with any already-matched known people in that specific photo
                                        existing_known = [str(n) for n in (mv.get("detected_people") or []) if str(n)]
                                        combined_people: list[str] = []
                                        seen_low: set[str] = set()
                                        for nm in existing_known + people:
                                            if nm.lower() not in seen_low:
                                                seen_low.add(nm.lower())
                                                combined_people.append(nm)
                                        new_folder = resolve_folder_for_people(
                                            combined_people,
                                            valid_folders_map,
                                            owner_name=owner_first,
                                            use_friends_folder_for_new=use_friends,
                                        )
                                        new_fname = _rename_image_for_people(mv.get("target_filename", cur_p.name), combined_people)
                                        updated_mv = retarget_applied_move(
                                            batch_id=last_b["batch_id"],
                                            current_destination=cur_p,
                                            new_target_folder=new_folder,
                                            new_filename=new_fname,
                                            people_names=combined_people,
                                            history_path=DEFAULT_HISTORY_PATH,
                                        )
                                        if updated_mv:
                                            mv.update(updated_mv)
                                            moved_cnt += 1
                                            last_folder = new_folder
                                    if moved_cnt:
                                        saved_note = (
                                            f" Saved **{people[0]}**'s face for instant offline matching."
                                            if len(people) == 1
                                            else ""
                                        )
                                        st.session_state["flash_success"] = (
                                            f"Moved **{moved_cnt}** photo(s) into `{last_folder}`.{saved_note}"
                                        )
                                        st.rerun()
                            if st.button(
                                "Skip",
                                key=f"applied_face_skip_{last_b['batch_id']}_{cid}",
                                width="stretch",
                            ):
                                for _, mv in group_items:
                                    mv["has_unknown_face"] = False
                                # Persist dismissal to history.json so it won't reappear on refresh
                                for hb in history.get("batches") or []:
                                    if hb.get("batch_id") == last_b.get("batch_id"):
                                        skip_dests = {str(mv.get("destination", "")) for _, mv in group_items}
                                        for hm in hb.get("moves") or []:
                                            if str(hm.get("destination", "")) in skip_dests:
                                                hm["has_unknown_face"] = False
                                        save_history(history, DEFAULT_HISTORY_PATH)
                                        break
                                st.rerun()

            if "last_applied_batch" in st.session_state:
                st.markdown(f"#### Completed · {last_b['file_count']} files moved")
                rows = [
                    {
                        "Original": m.get("source_display", ""),
                        "Destination Folder": m.get("target_folder", ""),
                        "New Name": m.get("target_filename", ""),
                        "Confidence": f"{m.get('confidence', 0)}%",
                    }
                    for m in (last_b.get("moves") or [])
                ]
                st.dataframe(rows, width="stretch", hide_index=True)

        if not current_plan:
            if inbox_dir is None:
                st.caption("Click **Browse Folder** above to pick any folder on your Mac.")
            elif pending_files:
                st.caption(
                    f"{len(pending_files)} file(s) ready in `{inbox_dir.name}`. "
                    "Click **Organize Everything** to sort immediately, or **Preview First** to review before moving."
                )
                with st.expander(f"View waiting files ({len(pending_files)})", expanded=False):
                    for p in pending_files[:50]:
                        try:
                            rel = p.relative_to(inbox_dir)
                        except ValueError:
                            rel = p.name
                        st.text(f"  {rel}")
                    if len(pending_files) > 50:
                        st.caption(f"...and {len(pending_files) - 50} more.")
            elif inbox_dir.exists() and "last_applied_batch" not in st.session_state:
                st.info(f"No files found in `{inbox_dir.name}`.")
        else:
            scan_sec = st.session_state.get("last_scan_sec", 0.0)
            plan_ver = st.session_state.get("plan_version", 0)

            unknown_preview = [
                (p_idx, p_item)
                for p_idx, p_item in enumerate(current_plan)
                if p_item.has_unknown_face and p_item.source_path.exists()
            ]
            if unknown_preview:
                owner_first = (load_user_context(DEFAULT_USER_CONTEXT_PATH).get("owner") or {}).get(
                    "first_name", "Prasiddha"
                )
                known_names = sorted(set(list(list_known_people(DEFAULT_REFERENCE_FACES_DIR).keys()) + [owner_first, "Apurva"]))

                raw_preview_clusters: dict[str, list[tuple[int, PlannedMove]]] = {}
                for p_idx, p_item in unknown_preview:
                    cid = str(p_item.face_cluster_id or f"single_{p_idx}")
                    raw_preview_clusters.setdefault(cid, []).append((p_idx, p_item))
                preview_clusters = {
                    cid: grp
                    for cid, grp in raw_preview_clusters.items()
                    if len(grp) >= MIN_UNKNOWN_FACE_PHOTOS_TO_ASK
                }

                if preview_clusters:
                    total_preview_photos = sum(len(grp) for grp in preview_clusters.values())
                    st.markdown(
                        f'<div class="sfo-face-banner">'
                        f'<div class="sfo-face-banner-title">New face detected ({len(preview_clusters)} person/group · {total_preview_photos} photo(s)) — Who is this?</div>'
                        f'<div class="sfo-face-banner-sub">Asked when more than 2 photos of the same new person are found (1–2 photos go straight to Friends). Enter their name once to update all matching photos and save their face offline.</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                for cid, group_items in preview_clusters.items():
                    _, rep_item = group_items[0]
                    cnt = len(group_items)
                    with st.container(border=True):
                        fc1, fc2, fc3 = st.columns([1.25, 2.55, 1.4])
                        sample_items = [it for _, it in group_items[:3]]
                        thumb_cols = fc1.columns(len(sample_items))
                        for tcol, sit in zip(thumb_cols, sample_items):
                            try:
                                f_thumb = render_thumbnail_bytes(
                                    str(sit.source_path), sit.source_path.stat().st_mtime
                                )
                            except OSError:
                                f_thumb = None
                            if f_thumb:
                                tcol.image(f_thumb, width=82 if len(sample_items) > 1 else 105)
                        title_txt = (
                            f"**{cnt} matching photos** (`{rep_item.source_display}` + {cnt - 1} more)"
                            if cnt > 1
                            else f"**{rep_item.source_display}**"
                        )
                        fc2.markdown(title_txt)
                        fc2.caption(f"Currently planned: `{rep_item.target_folder}` · Known: {', '.join(known_names)}")
                        entered = fc2.text_input(
                            "Person's name",
                            placeholder="e.g. Prasiddha, Apurva, Rohan (comma-separated if multiple)",
                            key=f"prev_face_name_{plan_ver}_{cid}",
                            label_visibility="collapsed",
                        )
                        folder_mode = fc2.radio(
                            "For a brand-new person, put in:",
                            options=["Own folder (Images/<Name>'s Images)", "Friends folder (Images/Prasiddha's Friends Images)"],
                            horizontal=True,
                            key=f"prev_face_mode_{plan_ver}_{cid}",
                            label_visibility="collapsed",
                        )
                        with fc3:
                            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
                            btn_label = f"Save & Update All ({cnt})" if cnt > 1 else "Save Face & Update"
                            if st.button(
                                btn_label,
                                type="primary",
                                key=f"prev_face_save_{plan_ver}_{cid}",
                                width="stretch",
                            ):
                                people = parse_people_input(entered)
                                if not people:
                                    st.warning("Type a name first.")
                                else:
                                    if len(people) == 1:
                                        save_reference_face(
                                            people[0], rep_item.source_path, ref_dir=DEFAULT_REFERENCE_FACES_DIR
                                        )
                                    use_friends = folder_mode.startswith("Friends")
                                    last_folder = ""
                                    for _, p_item in group_items:
                                        combined_people: list[str] = []
                                        seen_low: set[str] = set()
                                        for nm in list(p_item.detected_people) + people:
                                            if nm.lower() not in seen_low:
                                                seen_low.add(nm.lower())
                                                combined_people.append(nm)
                                        new_folder = resolve_folder_for_people(
                                            combined_people,
                                            valid_folders_map,
                                            owner_name=owner_first,
                                            use_friends_folder_for_new=use_friends,
                                        )
                                        new_fname = _rename_image_for_people(p_item.target_filename, combined_people)
                                        p_item.target_folder = new_folder
                                        p_item.target_filename = new_fname
                                        p_item.destination_path = output_dir / new_folder / new_fname
                                        p_item.has_unknown_face = False
                                        p_item.detected_people = combined_people
                                        last_folder = new_folder
                                    st.session_state["plan_version"] = plan_ver + 1
                                    saved_note = (
                                        f" Saved **{people[0]}**'s face for instant offline matching."
                                        if len(people) == 1
                                        else ""
                                    )
                                    st.session_state["flash_success"] = (
                                        f"Updated **{cnt}** photo(s) to `{last_folder}`.{saved_note}"
                                    )
                                    st.rerun()
                            if st.button(
                                "Skip",
                                key=f"prev_face_skip_{plan_ver}_{cid}",
                                width="stretch",
                            ):
                                for _, p_item in group_items:
                                    p_item.has_unknown_face = False
                                st.rerun()

            st.caption(f"Preview ready ({len(current_plan)} items · {scan_sec}s). Uncheck or edit any row before approving.")

            edited_plan: list[PlannedMove] = []
            selected_indices: list[int] = []

            for idx, item in enumerate(current_plan):
                with st.container(border=True):
                    c_chk, c_thumb, c_meta, c_dest = st.columns([0.38, 0.9, 2.5, 2.6])

                    checked = c_chk.checkbox(
                        "Include",
                        value=True,
                        key=f"chk_{plan_ver}_{idx}",
                        label_visibility="collapsed",
                    )

                    thumb_bytes = None
                    if item.source_path.exists():
                        try:
                            thumb_bytes = render_thumbnail_bytes(
                                str(item.source_path), item.source_path.stat().st_mtime
                            )
                        except OSError:
                            thumb_bytes = None
                    if thumb_bytes:
                        c_thumb.image(thumb_bytes, width=88)
                    else:
                        ext_label = (item.source_path.suffix.lstrip(".") or "FILE")[:5]
                        c_thumb.markdown(
                            f'<div class="sfo-file-tile">{ext_label}</div>',
                            unsafe_allow_html=True,
                        )

                    c_meta.markdown(f"**{item.source_display}**")
                    c_meta.markdown(
                        _badge_html(item.action, item.confidence, item.routing_method),
                        unsafe_allow_html=True,
                    )
                    c_meta.caption(item.reason)

                    folder_choices = list(all_folder_options)
                    if item.target_folder not in folder_choices:
                        folder_choices.insert(0, item.target_folder)
                    chosen_folder = c_dest.selectbox(
                        "Folder",
                        options=folder_choices,
                        index=folder_choices.index(item.target_folder),
                        key=f"folder_{plan_ver}_{idx}",
                    )
                    chosen_filename = c_dest.text_input(
                        "Filename",
                        value=item.target_filename,
                        key=f"fname_{plan_ver}_{idx}",
                    )

                    updated_item = PlannedMove(
                        source_path=item.source_path,
                        source_display=item.source_display,
                        action=item.action,
                        target_folder=chosen_folder,
                        target_filename=chosen_filename.strip() or item.target_filename,
                        destination_path=output_dir / chosen_folder / (chosen_filename.strip() or item.target_filename),
                        confidence=item.confidence,
                        routing_method=item.routing_method,
                        reason=item.reason,
                        sha256=item.sha256,
                        source_archive=item.source_archive,
                        duplicate_of=item.duplicate_of,
                        collision_renamed=item.collision_renamed,
                        has_unknown_face=item.has_unknown_face,
                        detected_people=list(item.detected_people),
                        face_cluster_id=item.face_cluster_id,
                    )
                    edited_plan.append(updated_item)
                    if checked:
                        selected_indices.append(idx)

            approved_items = [edited_plan[i] for i in selected_indices]
            if c_approve.button(
                f"Approve ({len(approved_items)})",
                type="primary",
                disabled=len(approved_items) == 0,
                width="stretch",
            ):
                batch = apply_plan(
                    approved_items,
                    inbox_dir=inbox_dir,
                    output_dir=output_dir,
                    history_path=DEFAULT_HISTORY_PATH,
                )
                st.session_state["flash_success"] = (
                    f"Moved **{batch['file_count']}** file(s) into `{output_dir.name}`."
                )
                st.session_state["last_applied_batch"] = batch
                st.session_state["current_plan"] = []
                st.rerun()

    # -------------------- TAB 2: ORGANIZED FOLDERS --------------------
    with tab_output:
        if total_organized == 0:
            st.caption(f"No organized folders inside `{output_dir}` yet.")
        else:
            st.caption(f"{total_organized} file(s) across {len(grouped_output)} folder(s) in `{output_dir}`")
            for folder_name in sorted(grouped_output.keys()):
                folder_files = grouped_output[folder_name]
                with st.expander(f"{folder_name}  ({len(folder_files)})", expanded=True):
                    for f in folder_files:
                        st.markdown(f"- `{f.name}`")

    # -------------------- TAB 3: HISTORY & UNDO --------------------
    with tab_history:
        batches = history.get("batches") or []
        if not batches:
            st.caption("No batches logged yet.")
        else:
            for batch in reversed(batches):
                bid = batch.get("batch_id", "")
                ts = str(batch.get("timestamp_utc", ""))[:19].replace("T", " ")
                is_undone = bool(batch.get("undone", False))
                status_text = "Undone" if is_undone else "Active"
                with st.expander(
                    f"{status_text} · {bid} · {batch.get('file_count', 0)} file(s) · {ts} UTC",
                    expanded=not is_undone,
                ):
                    if not is_undone:
                        b_cnt = int(batch.get("file_count", 0))
                        if st.button(f"↩ Restore {b_cnt} file(s)", key=f"undo_{bid}"):
                            res = undo_latest_batch(history_path=DEFAULT_HISTORY_PATH, batch_id=bid)
                            st.session_state["flash_success"] = (
                                f"Restored **{res['restored']}** file(s) from `{bid}`."
                            )
                            st.rerun()
                    for mv in batch.get("moves") or []:
                        st.markdown(
                            f"- `{mv.get('source_display', '')}` → "
                            f"`{mv.get('target_folder', '')}/{mv.get('target_filename', '')}`"
                        )

    # -------------------- TAB 4: PROFILE --------------------
    with tab_profile:
        st.caption("Stored locally in `user_context.yaml` (never pushed to GitHub).")
        ctx = load_user_context(DEFAULT_USER_CONTEXT_PATH)
        owner = ctx.get("owner") or {}
        edu = ctx.get("education") or {}
        ug = edu.get("undergrad") or {}
        mba = edu.get("mba") or {}
        aliases = ctx.get("organization_aliases") or {}

        with st.form("profile_form"):
            col_a, col_b = st.columns(2)
            first_name = col_a.text_input("First Name", value=owner.get("first_name", ""))
            full_name = col_b.text_input("Full Name", value=owner.get("full_name", ""))

            col_c, col_d = st.columns(2)
            ug_inst = col_c.text_input("Undergrad Institution", value=ug.get("institution", ""))
            ug_year = col_d.text_input("Graduation Year", value=str(ug.get("graduation_year", "")))

            col_e, col_f = st.columns(2)
            mba_inst = col_e.text_input("Grad / MBA Institution", value=mba.get("institution", ""))
            mba_prog = col_f.text_input("Program", value=mba.get("program", ""))

            alias_lines = "\n".join(
                f"{brand}: {', '.join(str(v) for v in variants)}"
                for brand, variants in aliases.items()
            )
            alias_text = st.text_area(
                "Organization Aliases (`ShortBrand: Legal Name 1, Legal Name 2`)",
                value=alias_lines,
                height=140,
            )

            if st.form_submit_button("Save Profile", type="primary"):
                parsed_aliases: dict[str, list[str]] = {}
                for line in alias_text.splitlines():
                    if ":" in line:
                        brand, rhs = line.split(":", 1)
                        brand_clean = brand.strip()
                        variants = [v.strip() for v in rhs.split(",") if v.strip()]
                        if brand_clean and variants:
                            parsed_aliases[brand_clean] = variants

                updated_ctx = dict(ctx)
                updated_ctx["owner"] = {"first_name": first_name.strip(), "full_name": full_name.strip()}
                updated_edu = dict(edu)
                updated_ug = dict(ug)
                updated_ug["institution"] = ug_inst.strip()
                if ug_year.strip().isdigit():
                    updated_ug["graduation_year"] = int(ug_year.strip())
                updated_edu["undergrad"] = updated_ug
                updated_mba = dict(mba)
                updated_mba["institution"] = mba_inst.strip()
                updated_mba["program"] = mba_prog.strip()
                updated_edu["mba"] = updated_mba
                updated_ctx["education"] = updated_edu
                updated_ctx["organization_aliases"] = parsed_aliases

                with open(DEFAULT_USER_CONTEXT_PATH, "w", encoding="utf-8") as fh:
                    yaml.safe_dump(updated_ctx, fh, sort_keys=False, allow_unicode=True)
                st.success("Profile saved.")

        st.markdown("---")
        st.markdown("#### Known People (Face Memory)")
        st.caption(
            "Saved locally in `reference_faces/` (gitignored, never pushed to GitHub). "
            "Whenever a new face appears in your photos, the organizer will ask you to name them here."
        )
        known_people = list_known_people(DEFAULT_REFERENCE_FACES_DIR)
        if known_people:
            cols_per_row = 4
            names_list = list(known_people.keys())
            for start_i in range(0, len(names_list), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for col_box, person_name in zip(row_cols, names_list[start_i : start_i + cols_per_row]):
                    ref_paths = known_people[person_name]
                    with col_box.container(border=True):
                        try:
                            p_thumb = render_thumbnail_bytes(str(ref_paths[0]), ref_paths[0].stat().st_mtime)
                        except OSError:
                            p_thumb = None
                        if p_thumb:
                            st.image(p_thumb, width=110)
                        st.markdown(f"**{person_name}**")
                        st.caption(f"{len(ref_paths)} reference photo(s)")
                        if st.button("Remove", key=f"del_face_{person_name}", width="stretch"):
                            delete_reference_person(person_name, ref_dir=DEFAULT_REFERENCE_FACES_DIR)
                            st.rerun()
        else:
            st.caption("No faces saved yet — upload a reference photo below or name faces as they're detected during a scan.")

        with st.expander("Add a person manually", expanded=False):
            m_col1, m_col2 = st.columns([1.4, 2.2])
            manual_name = m_col1.text_input("Name", placeholder="e.g. Prasiddha", key="manual_face_name")
            manual_upload = m_col2.file_uploader(
                "Clear face photo",
                type=["jpg", "jpeg", "png", "webp", "heic"],
                key="manual_face_upload",
            )
            if st.button("Save Reference Face", type="primary", key="manual_face_save"):
                parsed = parse_people_input(manual_name)
                if not parsed or manual_upload is None:
                    st.warning("Please enter a name and choose a photo.")
                else:
                    save_reference_face(parsed[0], manual_upload.getvalue(), ref_dir=DEFAULT_REFERENCE_FACES_DIR)
                    st.success(f"Saved **{parsed[0]}** to Face Memory.")
                    st.rerun()

    # -------------------- TAB 5: RULES --------------------
    with tab_rules:
        rows = [
            {
                "Folder": folder,
                "Type": meta.get("type", ""),
                "Retention": meta.get("retention", ""),
                "Routing": meta.get("routing", "ai"),
                "Description": meta.get("description", ""),
            }
            for folder, meta in sorted(valid_folders_map.items())
        ]
        st.dataframe(rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
