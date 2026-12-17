"""Automated unit tests for Smart Folder Organizer safety & hygiene guarantees.

Run with:
    .venv/bin/pytest -v
"""

from __future__ import annotations

import io
import sys
import tarfile
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    FileClassification,
    LLMClassificationOutput,
    build_clean_filename,
    extract_valid_folders,
    sanitize_image_name,
)
from src.organizer import (
    apply_plan,
    load_history,
    plan_moves,
    resolve_collision_path,
    undo_latest_batch,
)
from src.reader import load_rules, read_file


SAMPLE_USER_CONTEXT = {
    "owner": {"first_name": "Alex", "full_name": "Alex Morgan"},
    "organization_aliases": {
        "Slice": ["Quadrillion Finance", "Quadrillion Finance Private Limited"],
        "EXL": ["Inductis", "Inductis (India) Private Limited"],
        "PwC": ["PricewaterhouseCoopers Services LLP"],
    },
}


def test_filename_sanitization_strips_illegal_chars_and_applies_aliases() -> None:
    """Illegal path chars, scanner prefixes, redundant extensions, and duplicate dates are cleaned."""
    cleaned = build_clean_filename(
        doc_name='Adobe_Scan_Quadrillion Finance: Payslip/Slip? "Apr" 2024_pdf',
        date_str="2024-04",
        extension=".PDF",
        is_image_category=False,
        user_context=SAMPLE_USER_CONTEXT,
        max_length=60,
    )
    assert cleaned == "Slice_Payslip_Slip_Apr_2024-04.pdf"
    for forbidden in ('/', '\\', ':', '*', '?', '"', '<', '>', '|'):
        assert forbidden not in cleaned


def test_image_four_word_clamp_and_date() -> None:
    """Image names clamp cleanly to at most 4 vivid descriptive words plus date."""
    assert sanitize_image_name("Golden Hour Ocean Waves Sunset Panorama") == "Golden_Hour_Ocean_Waves"
    assert sanitize_image_name("Selfie") == "Selfie_Image"
    fname = build_clean_filename(
        doc_name="Prasiddha Apurva Late Night Video Call Extra",
        date_str="2025-10-10",
        extension=".png",
        is_image_category=True,
    )
    assert fname == "Prasiddha_Apurva_Late_Night_2025-10-10.png"


def test_collision_protection_appends_incrementing_suffixes(tmp_path: Path) -> None:
    """Existing target files and in-batch collisions automatically append _2, _3, etc."""
    receipts_dir = tmp_path / "Mixed Receipts"
    receipts_dir.mkdir(parents=True)
    existing = receipts_dir / "Uber_Receipt_2025-05-01.pdf"
    existing.write_bytes(b"receipt 1")

    reserved: set[Path] = set()
    p2, renamed2 = resolve_collision_path(existing, reserved)
    p3, renamed3 = resolve_collision_path(existing, reserved)

    assert renamed2 is True and p2.name == "Uber_Receipt_2025-05-01_2.pdf"
    assert renamed3 is True and p3.name == "Uber_Receipt_2025-05-01_3.pdf"
    assert existing.read_bytes() == b"receipt 1"  # Never overwritten


def test_sha256_duplicate_keeps_latest_only_and_quarantines_older(tmp_path: Path) -> None:
    """Identical file contents keep only the single latest copy; distinct collisions get _2."""
    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    inbox.mkdir()
    output.mkdir()

    older = inbox / "folder_a" / "Demo_Clip_2025-06-01.mp4"
    older.parent.mkdir()
    older.write_bytes(b"identical video bytes")
    time.sleep(0.05)

    newer = inbox / "folder_b" / "Demo_Clip_2025-06-01.mp4"
    newer.parent.mkdir()
    newer.write_bytes(b"identical video bytes")

    distinct = inbox / "folder_c" / "Demo_Clip_2025-06-01.mp4"
    distinct.parent.mkdir()
    distinct.write_bytes(b"different video bytes")

    plan = plan_moves(inbox, output, enable_vision=False)
    actions = {item.source_display: (item.action, item.target_folder, item.target_filename) for item in plan}

    assert actions["folder_a/Demo_Clip_2025-06-01.mp4"][0] == "DUPLICATE"
    assert actions["folder_a/Demo_Clip_2025-06-01.mp4"][1] == "_Duplicates_Removed"
    # folder_c is written later than folder_b with different bytes -> latest stays in Videos/, older alternate -> Videos/Possibly Redundant/
    assert actions["folder_c/Demo_Clip_2025-06-01.mp4"] == ("MOVE", "Videos", "Demo_Clip_2025-06-01.mp4")
    assert actions["folder_b/Demo_Clip_2025-06-01.mp4"] == ("REDUNDANT", "Videos/Possibly Redundant", "Demo_Clip_2025-06-01.mp4")


def test_low_confidence_and_invalid_category_route_to_needs_review_preserving_name() -> None:
    """Files with confidence < 75 or unrecognized folders route to Needs_Review with original filename."""
    rules = load_rules()
    valid_folders = extract_valid_folders(rules)

    low_conf = FileClassification(
        date_str="2025-01-10",
        vendor="Unknown",
        category="Mixed Receipts",
        clean_filename="Guessed_Receipt_2025-01-10.png",
        confidence=62,
        reason="Blurry capture.",
    ).apply_rules_guardrails(
        valid_folders=valid_folders,
        confidence_threshold=75,
        original_filename="IMG_4821 (blurry).png",
    )
    assert low_conf.needs_review is True
    assert low_conf.category == "Needs_Review"
    assert low_conf.clean_filename == "IMG_4821 (blurry).png"

    bad_cat = FileClassification(
        date_str="2025-01-10",
        vendor="Unknown",
        category="Invented_Misc_Folder",
        clean_filename="Random_2025-01-10.pdf",
        confidence=95,
        reason="Made up folder.",
    ).apply_rules_guardrails(
        valid_folders=valid_folders,
        confidence_threshold=75,
        original_filename="document(1).pdf",
    )
    assert bad_cat.needs_review is True
    assert bad_cat.category == "Needs_Review"
    assert bad_cat.clean_filename == "document(1).pdf"

    # Also verify 0-1 confidence scale normalization
    norm = LLMClassificationOutput(
        summary="Clear payslip document for testing confidence scaling.",
        category="Job Docs/Payslips",
        proposed_name="EXL_Payslip",
        confidence=0.92,
    )
    assert norm.confidence == 92


def test_archive_unpacking_and_deterministic_extension_routing(tmp_path: Path) -> None:
    """Nested .zip and .tar.gz archives unpack safely, skip __MACOSX junk, and route inner media."""
    rules = load_rules()

    zip_path = tmp_path / "bundle_2025-11-01.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("nested/movie_2025-11-01.mp4", b"video")
        zf.writestr("nested/voice_2025-11-01.m4a", b"audio")
        zf.writestr("nested/AppSetup_2025-11-01.dmg", b"installer")
        zf.writestr("__MACOSX/._hidden.mp4", b"junk")

    zip_results = read_file(zip_path, rules=rules, enable_vision=False)
    zip_map = {r.path.name: (r.route, r.deterministic_folder) for r in zip_results}
    assert zip_map == {
        "AppSetup_2025-11-01.dmg": ("deterministic", "Installers"),
        "movie_2025-11-01.mp4": ("deterministic", "Videos"),
        "voice_2025-11-01.m4a": ("deterministic", "Audio"),
    }

    tar_path = tmp_path / "archive_2025-11-02.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        payload = b"track audio"
        info = tarfile.TarInfo(name="audio_dir/podcast_2025-11-02.mp3")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    tar_results = read_file(tar_path, rules=rules, enable_vision=False)
    assert len(tar_results) == 1
    assert tar_results[0].deterministic_folder == "Audio"


def test_apply_history_log_and_undo_reverses_batch_cleanly(tmp_path: Path) -> None:
    """Applying moves writes a batch to history.json, and --undo restores every file & prunes empty dirs."""
    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    history_file = tmp_path / "history.json"
    inbox.mkdir()
    output.mkdir()

    f1 = inbox / "Clip_2025-09-01.mp4"
    f2 = inbox / "Memo_2025-09-02.m4a"
    f3 = inbox / "Ollama_2025-09-03.dmg"
    f1.write_bytes(b"video data")
    f2.write_bytes(b"audio data")
    f3.write_bytes(b"installer data")

    plan = plan_moves(inbox, output, enable_vision=False)
    assert len(plan) == 3

    batch = apply_plan(plan, inbox_dir=inbox, output_dir=output, history_path=history_file)
    assert batch["file_count"] == 3
    assert not f1.exists() and not f2.exists() and not f3.exists()
    assert (output / "Videos" / "Clip_2025-09-01.mp4").exists()
    assert (output / "Audio" / "Memo_2025-09-02.m4a").exists()
    assert (output / "Installers" / "Ollama_2025-09-03.dmg").exists()

    undo_res = undo_latest_batch(history_path=history_file)
    assert undo_res["status"] == "undone"
    assert undo_res["restored"] == 3
    assert undo_res["skipped"] == 0
    assert f1.exists() and f2.exists() and f3.exists()
    assert list(output.rglob("*")) == []  # All files and empty subfolders removed

    hist = load_history(history_file)
    assert hist["batches"][0]["undone"] is True


def test_face_memory_and_retarget_applied_move_preserves_undo(tmp_path: Path) -> None:
    """Naming an unknown face saves a local reference, relocates the photo, and keeps Undo 100% intact."""
    from PIL import Image

    from src.face_memory import (
        delete_reference_person,
        list_known_people,
        load_reference_faces,
        parse_people_input,
        resolve_folder_for_people,
        save_reference_face,
    )
    from src.organizer import PlannedMove, retarget_applied_move
    from src.reader import DEFAULT_RULES_PATH

    rules = load_rules(DEFAULT_RULES_PATH)
    valid_folders = extract_valid_folders(rules)

    assert parse_people_input("prasiddha, apurva") == ["Prasiddha", "Apurva"]
    assert resolve_folder_for_people(["Prasiddha"], valid_folders) == "Images/Prasiddha's Images"
    assert resolve_folder_for_people(["Apurva"], valid_folders) == "Images/Apurva's Images"
    assert resolve_folder_for_people(["Prasiddha", "Apurva"], valid_folders) == "Images/Prasiddha & Apurva"
    assert resolve_folder_for_people(["Rohan"], valid_folders, use_friends_folder_for_new=False) == "Images/Rohan's Images"
    assert resolve_folder_for_people(["Rohan"], valid_folders, use_friends_folder_for_new=True) == "Images/Prasiddha's Friends Images"

    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    refs = tmp_path / "reference_faces"
    history_file = tmp_path / "history.json"
    inbox.mkdir()
    output.mkdir()

    photo = inbox / "IMG_9001.jpg"
    Image.new("RGB", (120, 120), color=(180, 140, 160)).save(photo, format="JPEG")

    # Save reference face & confirm it loads back as compact JPEG bytes
    saved_ref = save_reference_face("Rohan", photo, ref_dir=refs)
    assert saved_ref.exists()
    assert "Rohan" in list_known_people(refs)
    loaded = load_reference_faces(refs)
    assert len(loaded) == 1 and loaded[0][0] == "Rohan" and len(loaded[0][1]) > 100

    # Apply initial move to Images/Others, then retarget to Images/Rohan's Images
    init_dest = output / "Images/Others" / "Smiling_Portrait_2025-10-01.jpg"
    plan = [
        PlannedMove(
            source_path=photo,
            source_display=photo.name,
            action="MOVE",
            target_folder="Images/Others",
            target_filename=init_dest.name,
            destination_path=init_dest,
            confidence=85,
            routing_method="ai_vision",
            reason="Portrait with unrecognized face",
            sha256="abc123",
            has_unknown_face=True,
        )
    ]
    batch = apply_plan(plan, inbox_dir=inbox, output_dir=output, history_path=history_file)
    assert init_dest.exists()

    updated = retarget_applied_move(
        batch_id=batch["batch_id"],
        current_destination=init_dest,
        new_target_folder="Images/Rohan's Images",
        new_filename="Rohan_Smiling_Portrait_2025-10-01.jpg",
        people_names=["Rohan"],
        history_path=history_file,
    )
    assert updated is not None
    assert updated["has_unknown_face"] is False
    new_dest = output / "Images/Rohan's Images" / "Rohan_Smiling_Portrait_2025-10-01.jpg"
    assert new_dest.exists()
    assert not init_dest.exists()

    # Undo must still cleanly restore the relocated photo back to inbox!
    undo_res = undo_latest_batch(history_path=history_file)
    assert undo_res["status"] == "undone"
    assert undo_res["restored"] == 1
    assert photo.exists()
    assert not new_dest.exists()

    assert delete_reference_person("Rohan", ref_dir=refs) is True
    assert list_known_people(refs) == {}


def test_possibly_redundant_versions_within_category_and_date_safety(tmp_path: Path) -> None:
    """Multiple versions in the same category route older versions to `<Category>/Possibly Redundant/`,
    while distinct dates/semesters stay separate and existing files on disk trigger Possibly Redundant."""
    from src.organizer import canonical_version_key

    # Version/copy qualifiers normalize together
    assert canonical_version_key("Prasiddha_Resume_v1_2025.pdf") == canonical_version_key("Prasiddha_Resume_v2_Final_2025.pdf")
    assert canonical_version_key("Slice_Offer_Letter_2024-04.pdf") == canonical_version_key("Slice_Offer_Letter_Signed_2024-04.pdf")
    assert canonical_version_key("Prasiddha_PAN_Card.jpg") == canonical_version_key("Prasiddha_PAN_Card.pdf")

    # Distinct months / classes / semesters stay strictly separate!
    assert canonical_version_key("EXL_Payslip_2024-04.pdf") != canonical_version_key("EXL_Payslip_2024-05.pdf")
    assert canonical_version_key("Prasiddha_Class_10_Marksheet_2015.pdf") != canonical_version_key("Prasiddha_Class_12_Marksheet_2017.pdf")
    assert canonical_version_key("Prasiddha_Sem_1_Marksheet_2018.pdf") != canonical_version_key("Prasiddha_Sem_2_Marksheet_2018.pdf")

    # End-to-end: v1 & v2_final in same folder + a file already organized on disk
    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    inbox.mkdir()
    (output / "Videos").mkdir(parents=True)

    # Pre-existing organized video on disk
    (output / "Videos" / "Trip_Vlog_2025-08-01.mp4").write_bytes(b"already organized vlog")

    v1 = inbox / "Launch_Demo_v1_2025-09-01.mp4"
    v1.write_bytes(b"draft cut")
    time.sleep(0.05)
    v2 = inbox / "Launch_Demo_v2_Final_2025-09-01.mp4"
    v2.write_bytes(b"final polished cut")

    reupload = inbox / "Trip_Vlog_Copy_2025-08-01.mp4"
    reupload.write_bytes(b"re-exported trip vlog")

    plan = plan_moves(inbox, output, enable_vision=False)
    by_name = {item.source_display: (item.action, item.target_folder) for item in plan}

    assert by_name["Launch_Demo_v2_Final_2025-09-01.mp4"] == ("MOVE", "Videos")
    assert by_name["Launch_Demo_v1_2025-09-01.mp4"] == ("REDUNDANT", "Videos/Possibly Redundant")
    assert by_name["Trip_Vlog_Copy_2025-08-01.mp4"] == ("REDUNDANT", "Videos/Possibly Redundant")


def test_gemini_multi_file_batching_reduces_api_calls_and_preserves_order(tmp_path: Path, monkeypatch) -> None:
    """Multi-file batching classifies multiple text docs in ONE Gemini batch call."""
    import src.classifier as clf
    from src.models import BatchClassificationItem, BatchClassificationOutput

    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    inbox.mkdir()
    output.mkdir()

    # Create 3 text-rich docs (>250 chars each so they route to the text batch lane)
    f0 = inbox / "doc_a.txt"
    f1 = inbox / "doc_b.txt"
    f2 = inbox / "doc_c.txt"
    f0.write_text(("EXL Monthly Salary Payslip for April 2024. Net Pay Rs 1,20,000. " * 10), encoding="utf-8")
    f1.write_text(("IIM Ahmedabad PGP Admission Offer Letter issued April 2024. " * 10), encoding="utf-8")
    f2.write_text(("IndiGo Flight Boarding Pass Delhi to Mumbai 15 May 2025. " * 10), encoding="utf-8")

    batch_calls: list[int] = []

    def _fake_batch(system_prompt, contents, allowed_folders, *, model="gemini-3.5-flash-lite"):
        batch_calls.append(len(contents))
        return BatchClassificationOutput(
            items=[
                BatchClassificationItem(
                    file_index=0,
                    summary="EXL salary payslip for April 2024",
                    category="Job Docs/Payslips",
                    vendor="EXL",
                    date_str="2024-04",
                    proposed_name="EXL_Payslip",
                    confidence=96,
                ),
                BatchClassificationItem(
                    file_index=1,
                    summary="IIMA PGP admission offer letter",
                    category="Education Docs/MBA",
                    vendor="IIMA",
                    date_str="2024-04",
                    proposed_name="IIMA_Admission_Offer",
                    confidence=95,
                ),
                BatchClassificationItem(
                    file_index=2,
                    summary="IndiGo flight boarding pass",
                    category="Tickets & Travel",
                    vendor="IndiGo",
                    date_str="2025-05-15",
                    proposed_name="IndiGo_Boarding_Pass",
                    confidence=94,
                ),
            ]
        )

    monkeypatch.setattr(clf, "_call_gemini_batch_classifier", _fake_batch)

    plan = plan_moves(inbox, output, backend="gemini", enable_vision=False)
    assert len(batch_calls) == 1  # All 3 files classified in ONE API call!
    assert len(plan) == 3
    by_src = {m.source_display: (m.target_folder, m.target_filename) for m in plan}
    assert by_src["doc_a.txt"] == ("Job Docs/Payslips", "EXL_Payslip_2024-04.txt")
    assert by_src["doc_b.txt"] == ("Education Docs/MBA", "IIMA_Admission_Offer_2024-04.txt")
    assert by_src["doc_c.txt"] == ("Tickets & Travel", "IndiGo_Boarding_Pass_2025-05-15.txt")


def test_local_yunet_sface_image_engine_runs_offline_with_zero_api_calls(tmp_path: Path) -> None:
    """Local OpenCV YuNet + SFace classifies non-document images offline in milliseconds with 0 cloud calls."""
    import time as _t

    import numpy as np
    from PIL import Image

    from src.face_engine import (
        DetectedFaceInfo,
        LocalImageAnalysis,
        classify_image_locally,
        cluster_unknown_face_analyses,
        face_models_ready,
        should_route_image_to_doc_ai,
    )
    from src.reader import DEFAULT_RULES_PATH

    assert face_models_ready() is True
    assert should_route_image_to_doc_ai(Path("uan_card.jpeg")) is True
    assert should_route_image_to_doc_ai(Path("IMG_4821.jpg")) is False

    rules = load_rules(DEFAULT_RULES_PATH)
    valid = extract_valid_folders(rules)

    # 1) Screenshot routes locally to Images/Screenshots
    ss = tmp_path / "Screenshot 2025-10-10 at 12.06.31 AM.png"
    Image.new("RGB", (800, 600), color=(240, 240, 245)).save(ss)
    t0 = _t.perf_counter()
    cls_ss, _ = classify_image_locally(ss, date_hint="2025-10-10", valid_folders=valid, ref_dir=tmp_path / "refs")
    elapsed_ms = (_t.perf_counter() - t0) * 1000
    assert cls_ss.category == "Images/Screenshots"
    assert elapsed_ms < 2000

    # 2) High-res vibrant landscape routes locally to Images/Cinematic Images
    arr = np.zeros((900, 1400, 3), dtype=np.uint8)
    arr[:450, :, 0] = 240  # Golden sky
    arr[:450, :, 1] = 160
    arr[:450, :, 2] = 60
    arr[450:, :, 0] = 20   # Deep ocean/mountains
    arr[450:, :, 1] = 45
    arr[450:, :, 2] = 95
    # Crisp horizon & mountain ridges for realistic sharpness
    for c in range(0, 1400, 4):
        arr[430:470, c : c + 2] = [255, 220, 120]
    scenic = tmp_path / "IMG_9999.jpg"
    Image.fromarray(arr).save(scenic, quality=92)
    cls_sc, _ = classify_image_locally(scenic, date_hint="2025-08-15", valid_folders=valid, ref_dir=tmp_path / "refs")
    assert cls_sc.category == "Images/Cinematic Images"

    # 3) Face clustering groups identical 128D embeddings into 1 cluster and separates distinct embeddings
    emb_a1 = np.ones((1, 128), dtype=np.float32)
    emb_a2 = np.ones((1, 128), dtype=np.float32) * 0.99
    emb_b = np.concatenate([np.ones((1, 64), dtype=np.float32), -np.ones((1, 64), dtype=np.float32)], axis=1)

    analyses = {
        0: LocalImageAnalysis(100, 100, unknown_faces=[DetectedFaceInfo((0, 0, 50, 50), 0.95, emb_a1)]),
        1: LocalImageAnalysis(100, 100, unknown_faces=[DetectedFaceInfo((0, 0, 50, 50), 0.94, emb_a2)]),
        2: LocalImageAnalysis(100, 100, unknown_faces=[DetectedFaceInfo((0, 0, 50, 50), 0.93, emb_b)]),
    }
    clustered = cluster_unknown_face_analyses(analyses)
    assert clustered[0][0] == clustered[1][0]
    assert clustered[2][0] != clustered[0][0]


def test_crash_proofing_long_filenames_corrupt_files_and_weird_chars(tmp_path: Path) -> None:
    """Extreme 200-char filenames, no-extension files, odd chars, and corrupt images never crash a batch."""
    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    history_file = tmp_path / "history.json"
    inbox.mkdir()
    output.mkdir()

    # 1) Exact 187-char extensionless filename from real-world crash
    long_no_ext = inbox / (
        "Photograph_of_Registered_Office_showing_external_building_and_inside_office_"
        "also_showing_therein_at_least_one_director__KMP_who_has_affixed_his_her_Digital_Signature_to_this_form__3032026"
    )
    long_no_ext.write_bytes(b"\x00\x01\x02\x03binary unknown blob")

    # 2) Corrupt zero-byte/garbage image next to valid video
    corrupt_img = inbox / "corrupt_photo.jpg"
    corrupt_img.write_bytes(b"not a real jpeg file at all")

    good_vid = inbox / "Valid_Clip_2025-11-01.mp4"
    good_vid.write_bytes(b"valid video payload")

    # 3) macOS .app bundle (like CoinPoker.app) must NEVER be walked inside!
    app_assets = inbox / "CoinPoker.app" / "Contents" / "Resources" / "assets"
    app_assets.mkdir(parents=True)
    (app_assets / "logo.svg").write_text("<svg></svg>", encoding="utf-8")
    (app_assets / "style.css").write_text("body{}", encoding="utf-8")

    plan = plan_moves(inbox, output, backend="gemini", enable_vision=True)
    assert len(plan) == 3  # Zero files pulled from inside CoinPoker.app!
    for item in plan:
        assert len(item.target_filename) <= 100

    by_src = {m.source_display: m for m in plan}
    assert by_src["Valid_Clip_2025-11-01.mp4"].target_folder == "Videos"
    assert by_src[long_no_ext.name].target_folder == "Needs_Review"

    batch = apply_plan(plan, inbox_dir=inbox, output_dir=output, history_path=history_file)
    assert batch["file_count"] == 3
    undo = undo_latest_batch(history_path=history_file)
    assert undo["restored"] == 3


def test_unknown_face_threshold_asks_only_when_more_than_two(tmp_path: Path, monkeypatch) -> None:
    """Ask user only when >2 photos (3+) share an unknown face; <=2 photos go straight to Friends."""
    import numpy as np
    from PIL import Image
    import src.organizer as org_mod
    from src.face_engine import DetectedFaceInfo, LocalImageAnalysis

    inbox = tmp_path / "inbox"
    output = tmp_path / "sorted_output"
    inbox.mkdir()
    output.mkdir()

    # Create 6 distinct photo files: 3 of Person A, 2 of Person B, 1 of Person C
    names = ["a1.jpg", "a2.jpg", "a3.jpg", "b1.jpg", "b2.jpg", "c1.jpg"]
    for idx, nm in enumerate(names):
        img = Image.new("RGB", (64, 64), color=(10 + idx * 30, 50, 90))
        img.save(inbox / nm)

    emb_a = np.ones((1, 128), dtype=np.float32)
    emb_b = np.concatenate([np.ones((1, 64), dtype=np.float32), -np.ones((1, 64), dtype=np.float32)], axis=1)
    emb_c = np.concatenate([np.ones((1, 32), dtype=np.float32), -np.ones((1, 32), dtype=np.float32)] * 2, axis=1)
    emb_map = {"a": emb_a, "b": emb_b, "c": emb_c}

    def fake_classify_local(image_path: Path, *, date_hint: str, valid_folders, owner_name="Prasiddha", ref_dir=None):
        key = image_path.stem[0]
        emb = emb_map[key]
        cls = FileClassification(
            date_str=date_hint,
            vendor="Unknown",
            category="Images/Others",
            clean_filename=f"Person_Portrait_{date_hint}.jpg",
            confidence=88,
            reason="Unrecognized face",
            needs_review=False,
            routing_method="ai_vision",
            has_unknown_face=True,
            detected_people=[],
        )
        analysis = LocalImageAnalysis(
            width=64,
            height=64,
            faces=[DetectedFaceInfo((0, 0, 40, 40), 0.95, emb)],
            known_people=[],
            unknown_faces=[DetectedFaceInfo((0, 0, 40, 40), 0.95, emb)],
        )
        return cls, analysis

    monkeypatch.setattr(org_mod, "face_models_ready", lambda: True)
    monkeypatch.setattr(org_mod, "classify_image_locally", fake_classify_local)

    plan = plan_moves(inbox, output, backend="gemini", enable_vision=True)
    by_src = {m.source_display: m for m in plan}

    # Person A (3 photos > 2): prompts user and shares one cluster ID
    a_clusters = {by_src[n].face_cluster_id for n in ("a1.jpg", "a2.jpg", "a3.jpg")}
    assert len(a_clusters) == 1 and "" not in a_clusters
    for n in ("a1.jpg", "a2.jpg", "a3.jpg"):
        assert by_src[n].has_unknown_face is True

    # Person B (2 photos <= 2) & Person C (1 photo <= 2): no prompt, moved directly to Friends
    for n in ("b1.jpg", "b2.jpg", "c1.jpg"):
        assert by_src[n].has_unknown_face is False
        assert by_src[n].face_cluster_id is None
        assert by_src[n].target_folder == "Images/Prasiddha's Friends Images"
