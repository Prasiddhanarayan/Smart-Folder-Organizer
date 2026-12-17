"""Local Offline Image & Face Engine using OpenCV YuNet (detection) + SFace (128D recognition).

100% offline (~50-80ms/photo on Apple Silicon), zero cloud API calls:
- Detects faces with YuNet ONNX (`face_detection_yunet_2023mar.onnx`)
- Computes 128D biometric embeddings with SFace ONNX (`face_recognition_sface_2021dec.onnx`)
- Matches faces against local reference photos in `reference_faces/<PersonName>/` via cosine similarity
- Clusters unrecognized faces across a batch so the user names each new person ONCE instead of photo-by-photo
- Classifies non-face images locally into Screenshots, Cinematic Images, or Others
"""

from __future__ import annotations

import io
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from src.face_memory import (
    DEFAULT_REFERENCE_FACES_DIR,
    list_known_people,
    resolve_folder_for_people,
)
from src.models import FileClassification, build_clean_filename

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = _PROJECT_ROOT / "models"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
YUNET_URL = f"https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/{YUNET_FILENAME}"
SFACE_URL = f"https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/{SFACE_FILENAME}"

# Official OpenCV SFace cosine similarity threshold (higher = stricter match)
SFACE_COSINE_THRESHOLD = 0.363
SFACE_CLUSTER_THRESHOLD = 0.38
YUNET_SCORE_THRESHOLD = 0.72
MIN_FACE_PIXELS = 24

_DOC_IMAGE_NAME_RE = re.compile(
    r"(?:aadhar|aadhaar|pan[_\s-]?card|uan|passport|receipt|invoice|ticket|boarding|"
    r"marksheet|scorecard|offer|payslip|salary|certificate|id[_\s-]?card|sign|signature|"
    r"tax|epfo|admit|result|bill|voucher|challan|loan|statement)",
    flags=re.IGNORECASE,
)
_SCREENSHOT_NAME_RE = re.compile(
    r"^(?:screenshot|screen\s*shot|screen_shot|scrn|capture)",
    flags=re.IGNORECASE,
)

_YUNET_DETECTOR: Any = None
_SFACE_RECOGNIZER: Any = None
_REF_EMBEDDINGS_CACHE: dict[tuple[str, tuple[tuple[str, float], ...]], dict[str, list[np.ndarray]]] = {}


@dataclass
class DetectedFaceInfo:
    """Single detected face with 128D SFace embedding, matched name (if known), and cropped JPEG preview."""

    bbox: tuple[int, int, int, int]
    score: float
    embedding: np.ndarray
    matched_person: Optional[str] = None
    match_score: float = 0.0
    crop_jpeg: Optional[bytes] = None


@dataclass
class LocalImageAnalysis:
    """Full local YuNet + SFace analysis of one image file."""

    width: int
    height: int
    faces: list[DetectedFaceInfo] = field(default_factory=list)
    known_people: list[str] = field(default_factory=list)
    unknown_faces: list[DetectedFaceInfo] = field(default_factory=list)
    is_screenshot: bool = False
    is_cinematic: bool = False
    has_camera_exif: bool = False


def ensure_face_models(models_dir: Path = DEFAULT_MODELS_DIR) -> tuple[Path, Path]:
    """Return local paths to YuNet and SFace ONNX weights, downloading from OpenCV Zoo if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    yunet_path = models_dir / YUNET_FILENAME
    sface_path = models_dir / SFACE_FILENAME

    for path, url in ((yunet_path, YUNET_URL), (sface_path, SFACE_URL)):
        if not path.exists() or path.stat().st_size < 10_000:
            tmp = path.with_suffix(".onnx.tmp")
            urllib.request.urlretrieve(url, str(tmp))
            tmp.replace(path)

    return yunet_path, sface_path


def face_models_ready(models_dir: Path = DEFAULT_MODELS_DIR) -> bool:
    """Return True if both YuNet and SFace ONNX weights are already present locally."""
    return (
        (models_dir / YUNET_FILENAME).exists()
        and (models_dir / SFACE_FILENAME).exists()
    )


def _get_yunet(models_dir: Path = DEFAULT_MODELS_DIR) -> Any:
    global _YUNET_DETECTOR
    if _YUNET_DETECTOR is None:
        yunet_path, _ = ensure_face_models(models_dir)
        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (320, 320),
            score_threshold=YUNET_SCORE_THRESHOLD,
            nms_threshold=0.3,
            top_k=500,
        )
    return _YUNET_DETECTOR


def _get_sface(models_dir: Path = DEFAULT_MODELS_DIR) -> Any:
    global _SFACE_RECOGNIZER
    if _SFACE_RECOGNIZER is None:
        _, sface_path = ensure_face_models(models_dir)
        _SFACE_RECOGNIZER = cv2.FaceRecognizerSF.create(str(sface_path), "")
    return _SFACE_RECOGNIZER


def _load_bgr_image(image_path: Path, *, max_dim: int = 1024) -> tuple[Optional[np.ndarray], int, int, bool]:
    """Load an image (including HEIC) via Pillow with EXIF orientation, returning (bgr, orig_w, orig_h, has_camera_exif)."""
    try:
        with Image.open(image_path) as raw:
            exif = raw.getexif() if hasattr(raw, "getexif") else None
            has_camera_exif = bool(exif and (271 in exif or 272 in exif or 36867 in exif))
            im = ImageOps.exif_transpose(raw).convert("RGB")
        orig_w, orig_h = im.size
        if max(orig_w, orig_h) > max_dim:
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb = np.asarray(im, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, orig_w, orig_h, has_camera_exif
    except Exception:
        return None, 0, 0, False


def _extract_face_crop_jpeg(bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> Optional[bytes]:
    """Crop a clean square padded thumbnail around a detected face for UI display."""
    h_img, w_img = bgr.shape[:2]
    x, y, w, h = bbox
    pad_x = int(w * 0.35)
    pad_y = int(h * 0.35)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    crop_rgb = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    im = Image.fromarray(crop_rgb)
    im.thumbnail((160, 160), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82, optimize=True)
    return buf.getvalue()


def _detect_and_embed_bgr(
    bgr: np.ndarray,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    include_crops: bool = True,
) -> list[DetectedFaceInfo]:
    """Run YuNet detection + SFace 128D embedding extraction on a BGR image."""
    detector = _get_yunet(models_dir)
    recognizer = _get_sface(models_dir)

    h_img, w_img = bgr.shape[:2]
    detector.setInputSize((w_img, h_img))
    _, raw_faces = detector.detect(bgr)
    if raw_faces is None or len(raw_faces) == 0:
        return []

    results: list[DetectedFaceInfo] = []
    for row in raw_faces:
        x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        score = float(row[-1])
        if w < MIN_FACE_PIXELS or h < MIN_FACE_PIXELS or score < YUNET_SCORE_THRESHOLD:
            continue
        try:
            aligned = recognizer.alignCrop(bgr, row)
            emb = recognizer.feature(aligned).copy()
        except Exception:
            continue
        crop = _extract_face_crop_jpeg(bgr, (x, y, w, h)) if include_crops else None
        results.append(DetectedFaceInfo(bbox=(x, y, w, h), score=score, embedding=emb, crop_jpeg=crop))

    # Sort largest/most prominent face first
    results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
    return results


def load_reference_embeddings(
    ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, list[np.ndarray]]:
    """Compute & cache 128D SFace embeddings for every saved person inside `reference_faces/`."""
    known = list_known_people(ref_dir)
    sig: list[tuple[str, float]] = []
    for person_name, paths in known.items():
        for p in paths[:5]:
            try:
                sig.append((f"{person_name}:{p.name}", p.stat().st_mtime))
            except OSError:
                continue
    cache_key = (str(Path(ref_dir).resolve()), tuple(sig))
    if cache_key in _REF_EMBEDDINGS_CACHE:
        return _REF_EMBEDDINGS_CACHE[cache_key]

    emb_map: dict[str, list[np.ndarray]] = {}
    for person_name, paths in known.items():
        person_embs: list[np.ndarray] = []
        for p in paths[:5]:
            bgr, _, _, _ = _load_bgr_image(p, max_dim=800)
            if bgr is None:
                continue
            faces = _detect_and_embed_bgr(bgr, models_dir=models_dir, include_crops=False)
            if faces:
                # Take the largest/primary face in the reference photo
                person_embs.append(faces[0].embedding)
        if person_embs:
            emb_map[person_name] = person_embs

    if len(_REF_EMBEDDINGS_CACHE) > 4:
        _REF_EMBEDDINGS_CACHE.clear()
    _REF_EMBEDDINGS_CACHE[cache_key] = emb_map
    return emb_map


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray, *, models_dir: Path = DEFAULT_MODELS_DIR) -> float:
    """Compute SFace cosine similarity between two 128D face embeddings."""
    recognizer = _get_sface(models_dir)
    return float(recognizer.match(emb_a, emb_b, cv2.FaceRecognizerSF_FR_COSINE))


def should_route_image_to_doc_ai(image_path: Path) -> bool:
    """Return True if an image's filename strongly indicates a document/ID/receipt/signature."""
    return bool(_DOC_IMAGE_NAME_RE.search(image_path.stem))


def _is_cinematic_photo(bgr: np.ndarray, orig_w: int, orig_h: int, has_camera_exif: bool) -> bool:
    """Fast local aesthetic heuristic (~10ms) to identify high-quality non-face photos."""
    if max(orig_w, orig_h) < 1200 or min(orig_w, orig_h) < 700:
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[:, :, 1].mean())
    std_val = float(hsv[:, :, 2].std())
    if has_camera_exif and sharpness >= 40.0 and std_val >= 35.0:
        return True
    return sharpness >= 90.0 and mean_sat >= 42.0 and std_val >= 42.0


def analyze_image_locally(
    image_path: Path,
    *,
    ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> LocalImageAnalysis:
    """Analyze an image 100% locally with YuNet + SFace (~50-80ms)."""
    bgr, orig_w, orig_h, has_camera_exif = _load_bgr_image(image_path, max_dim=1024)
    if bgr is None:
        return LocalImageAnalysis(width=0, height=0)

    is_screenshot = bool(_SCREENSHOT_NAME_RE.match(image_path.stem))
    ref_embs = load_reference_embeddings(ref_dir, models_dir=models_dir)
    faces = _detect_and_embed_bgr(bgr, models_dir=models_dir, include_crops=True)

    known_seen: set[str] = set()
    known_people: list[str] = []
    unknown_faces: list[DetectedFaceInfo] = []

    for face in faces:
        best_person: Optional[str] = None
        best_score = -1.0
        for person_name, person_embs in ref_embs.items():
            for ref_emb in person_embs:
                sim = cosine_similarity(face.embedding, ref_emb, models_dir=models_dir)
                if sim > best_score:
                    best_score = sim
                    best_person = person_name
        if best_person and best_score >= SFACE_COSINE_THRESHOLD:
            face.matched_person = best_person
            face.match_score = best_score
            if best_person.lower() not in known_seen:
                known_seen.add(best_person.lower())
                known_people.append(best_person)
        else:
            unknown_faces.append(face)

    is_cinematic = False
    if not faces and not is_screenshot:
        is_cinematic = _is_cinematic_photo(bgr, orig_w, orig_h, has_camera_exif)

    return LocalImageAnalysis(
        width=orig_w,
        height=orig_h,
        faces=faces,
        known_people=known_people,
        unknown_faces=unknown_faces,
        is_screenshot=is_screenshot,
        is_cinematic=is_cinematic,
        has_camera_exif=has_camera_exif,
    )


def classify_image_locally(
    image_path: Path,
    *,
    date_hint: str,
    valid_folders: dict[str, dict[str, Any]],
    owner_name: str = "Prasiddha",
    ref_dir: str | Path = DEFAULT_REFERENCE_FACES_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[FileClassification, LocalImageAnalysis]:
    """Classify a photo 100% offline using YuNet + SFace (~50-80ms, 0 API calls)."""
    analysis = analyze_image_locally(image_path, ref_dir=ref_dir, models_dir=models_dir)
    ext = image_path.suffix.lower() or ".jpg"

    # Ensure dedicated folders for known people are recognized as valid destinations
    extended_valid = dict(valid_folders)
    for person_name in analysis.known_people:
        pf = f"Images/{person_name}'s Images"
        if not any(k.lower() == pf.lower() for k in extended_valid):
            extended_valid[pf] = {"type": "image", "routing": "local_face"}

    if analysis.is_screenshot and not analysis.faces:
        category = "Images/Screenshots"
        base_name = "Screen_Capture"
        reason = "Local image classifier: Screenshot detected."
        confidence = 95
        has_unknown = False
    elif analysis.faces:
        if analysis.known_people and not analysis.unknown_faces:
            category = resolve_folder_for_people(
                analysis.known_people,
                extended_valid,
                owner_name=owner_name,
                use_friends_folder_for_new=False,
            )
            if len(analysis.known_people) == 1:
                base_name = f"{analysis.known_people[0]}_Portrait"
            elif len(analysis.known_people) == 2:
                base_name = f"{analysis.known_people[0]}_{analysis.known_people[1]}_Photo"
            else:
                base_name = f"{owner_name}_Friends_Group"
            names_str = ", ".join(analysis.known_people)
            reason = f"Local SFace match: {names_str} ({len(analysis.faces)} face(s))."
            confidence = 95
            has_unknown = False
        elif analysis.known_people and analysis.unknown_faces:
            # Known person(s) + at least one unrecognized face
            category = (
                "Images/Prasiddha's Friends Images"
                if "Images/Prasiddha's Friends Images" in extended_valid
                else "Images/Others"
            )
            base_name = f"{analysis.known_people[0]}_Friends_Photo"
            names_str = ", ".join(analysis.known_people)
            reason = (
                f"Local SFace: {names_str} + {len(analysis.unknown_faces)} unrecognized face(s) — "
                "name new face in localhost."
            )
            confidence = 88
            has_unknown = True
        else:
            # Only unrecognized face(s)
            category = "Images/Others"
            base_name = "Group_Portrait" if len(analysis.unknown_faces) > 1 else "Person_Portrait"
            reason = (
                f"Local YuNet detected {len(analysis.unknown_faces)} unrecognized face(s) — "
                "name in localhost to save & move."
            )
            confidence = 88
            has_unknown = True
    elif analysis.is_cinematic:
        category = "Images/Cinematic Images"
        base_name = "Cinematic_Scene_Photo"
        reason = f"Local image classifier: High-res non-face photo ({analysis.width}x{analysis.height})."
        confidence = 90
        has_unknown = False
    else:
        category = "Images/Others"
        base_name = "Visual_Photo"
        reason = "Local image classifier: General non-face image."
        confidence = 85
        has_unknown = False

    clean_name = build_clean_filename(
        doc_name=base_name,
        date_str=date_hint,
        extension=ext,
        is_image_category=True,
    )
    cls = FileClassification(
        date_str=date_hint,
        vendor="Unknown",
        category=category,
        clean_filename=clean_name,
        confidence=confidence,
        reason=reason[:300],
        needs_review=False,
        routing_method="ai_vision",
        has_unknown_face=has_unknown,
        detected_people=list(analysis.known_people),
    )
    return cls, analysis


def cluster_unknown_face_analyses(
    analyses_by_index: dict[int, LocalImageAnalysis],
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[int, tuple[str, Optional[bytes]]]:
    """Cluster unrecognized faces across a batch via 128D SFace cosine similarity.

    Returns `{item_index: (cluster_id, representative_face_crop_jpeg)}` so the user names each
    unique new person ONCE instead of photo-by-photo.
    """
    clusters: list[tuple[str, list[np.ndarray], Optional[bytes]]] = []
    assigned: dict[int, tuple[str, Optional[bytes]]] = {}

    for idx in sorted(analyses_by_index.keys()):
        analysis = analyses_by_index[idx]
        if not analysis.unknown_faces:
            continue
        primary_face = analysis.unknown_faces[0]
        emb = primary_face.embedding

        matched_cid: Optional[str] = None
        matched_crop: Optional[bytes] = None
        best_sim = -1.0
        for cid, c_embs, c_crop in clusters:
            sim = max(cosine_similarity(emb, ce, models_dir=models_dir) for ce in c_embs)
            if sim >= SFACE_CLUSTER_THRESHOLD and sim > best_sim:
                best_sim = sim
                matched_cid = cid
                matched_crop = c_crop

        if matched_cid is not None:
            for cid, c_embs, _ in clusters:
                if cid == matched_cid and len(c_embs) < 5:
                    c_embs.append(emb)
                    break
            assigned[idx] = (matched_cid, matched_crop or primary_face.crop_jpeg)
        else:
            new_cid = f"face_cluster_{len(clusters) + 1}"
            clusters.append((new_cid, [emb], primary_face.crop_jpeg))
            assigned[idx] = (new_cid, primary_face.crop_jpeg)

    return assigned
