# 📂 Smart Folder Organizer

Turn any messy folder (`Downloads`, `Desktop`, `Documents`, or any folder on your Mac) of random PDFs, bills, IDs, Word/Excel files, ZIPs, screenshots, and photos into **clean, neatly named, dated folders in 1 click** — with a **1-click Undo button** if you ever change your mind.

---

## 🎬 Watch the Demo

👉 [Watch the walkthrough (`demo/demo.mp4`)](demo/demo.mp4)

---

## ✨ What It Does For You

- **Renames messy files automatically:** Turns cryptic files like `Adobe Scan 14 Aug.pdf` or `IMG_4821.jpg` into clear names like `EXL_Payslip_2024-04.pdf` or `Prasiddha_Portrait_2025-08-15.jpg`.
- **Sorts photos by face (100% offline):** Recognizes faces right on your laptop with zero cloud uploads. If it sees **more than 2 photos** of someone new, it asks you their name once and moves all their photos together (1–2 photos of a new face go straight to *Friends*).
- **Cleans up clutter safely:**
  - Exact duplicate files → keeps only the latest copy (`_Duplicates_Removed/`).
  - Multiple versions of the same document (like `Resume_v1.pdf` and `Resume_v2.pdf`) → keeps the latest and puts older versions in a `Possibly Redundant/` subfolder for your call.
  - Unsure files → parked safely in `Needs_Review/` without changing their names.
  - Never overwrites files and never touches macOS apps (`.app`).
- **1-Click Undo:** Made a mistake? Click **↩ Undo Last** to put every single file right back where it came from.
- **Fast or 100% Offline:** Uses Google's free **Gemini Flash** API by default (~0.6s per file), or flip one switch to **Local Ollama** to run completely offline with Wi-Fi off.

---

## 🚀 Set It Up on Your Mac in 3 Minutes

### What You Need First
1. **macOS** (or Linux) with **Python 3.10+**
2. **A free Gemini API key** — get one in 30 seconds at [Google AI Studio](https://aistudio.google.com/apikey) *(or skip the key and install [Ollama](https://ollama.com/download) if you want 100% offline mode)*.

---

### Step 1: Download & Run Setup
Open **Terminal** on your Mac and paste these 3 lines:

```bash
git clone https://github.com/Prasiddhanarayan/Smart-Folder-Organizer.git
cd Smart-Folder-Organizer
./setup.sh
```

That's it! `setup.sh` installs everything automatically and drops a **Smart Folder Organizer** shortcut right on your Desktop.

---

### Step 2: Open the App
Double-click **`Smart Folder Organizer.command`** on your **Desktop** (or **`Launch_Organizer.command`** inside this folder).

Your browser will open **`http://localhost:8501`** automatically.

---

### Step 3: Organize Your Files
1. **First time only:** Paste your free Gemini API key in the left sidebar (it's saved privately on your computer in `.env`).
2. *(Optional)* Click the **Profile** tab to add your name, college, or company names so file naming is even smarter.
3. Click **Browse Folder** and pick any messy folder on your Mac.
4. Click **Organize Everything** (or click **Preview First** if you want to check the plan before anything moves).
5. Your sorted folders appear on your **Desktop** (or any destination folder you pick) — and you can click **↩ Undo Last** anytime!

---

## ⚙️ Want to Customize the Folders?

- **Personal details & known faces:** Manage them right inside the **Profile** tab of the web app.
- **Folder names & rules:** Edit [`rules.yaml`](rules.yaml) in plain English to tweak categories or naming rules.

---

## 🔒 Privacy First

Your personal data never leaves your machine or enters GitHub:
- `.env` (API keys), `user_context.yaml` (your profile), `reference_faces/` (saved faces), and `history.json` (move history) are all gitignored.
- Face detection & recognition run **100% offline** on your laptop.
- Switch to **Local Ollama** in the sidebar to run document classification **100% offline** too (0 bytes sent to the cloud).

---

<details>
<summary><strong>🛠️ For Developers: Architecture, Benchmarks, CLI & Automated Tests</strong></summary>

### System Architecture

```mermaid
flowchart LR
    A["Selected Folder"] --> B["Multi-Format Router\nsrc/reader.py (skips .app bundles)"]
    B -->|".zip / .tar.gz"| B1["Safe Archive Unpacker"] --> B
    B -->|".mp4 .m4a .dmg .epub .py"| C1["Deterministic Route (~7ms)"]
    B -->|"Photos (.jpg .png .heic)"| C2["Offline OpenCV YuNet + SFace\n(~60ms/photo · 0 cloud bytes)"]
    B -->|"PDFs / Office / Scans"| C3["pypdf + Office + pypdfium2"]

    C1 --> D["SHA-256 Exact Dedup"]
    C2 --> D
    C3 --> D

    D --> E{"Dual Document AI"}
    E -->|"Fast Batched (up to 8/call)"| E1["Gemini Flash API\n(Auto quota failover)"]
    E -->|"100% Offline"| E2["Local Ollama\nqwen2.5:3b + qwen2.5vl:3b"]

    E1 --> F["Pydantic Guardrails +\nPossibly Redundant Check"]
    E2 --> F

    F --> G["Collision Guard (_2, _3)\n& Atomic history.json"]
    G --> H["Organized Folders +\n1-Click Undo / Watchdog"]
```

### Benchmark & Test Results

Reproducible via `.venv/bin/python src/benchmark.py --backend both` (full log in [`benchmark_results.md`](benchmark_results.md)):

| Engine | Model | Accuracy | Speed | Cloud Data |
|---|---|---:|---:|---|
| **Gemini Flash (Batched)** | `gemini-3.5-flash-lite` / `3.1-flash-lite` | **19/20 (95.0%)** | **~0.58s / file** | API JSON + compact previews |
| **Offline Face Engine** | OpenCV `YuNet` + `SFace` (ONNX) | Local 128D cosine | **~50–80 ms / photo** | **0 bytes (Offline)** |
| **Offline Document AI** | Ollama `qwen2.5:3b` + `qwen2.5vl:3b` | **18/20 (90.0%)** | **5.11s / file** | **0 bytes (Offline)** |

- **Automated Tests:** `13 / 13 passed` (`pytest`) covering filename hygiene, 4-word image clamp, collision protection, SHA-256 dedup, `<75%` review safety, archive unpacking, apply + undo, face memory + retargeting, `Possibly Redundant/`, Gemini multi-file batching, offline `YuNet + SFace` clustering, `>2` photo face-prompt threshold, and crash-proofing (187-char names, corrupt JPEGs, `.app` bundles).

### Optional CLI & Background Watcher

```bash
# Dry-run preview (moves nothing)
.venv/bin/python src/organizer.py --dry-run --inbox "$HOME/Downloads" --output "$HOME/Desktop"

# Organize via Gemini (or pass --backend ollama for 100% offline)
.venv/bin/python src/organizer.py --apply --backend gemini --inbox "$HOME/Downloads" --output "$HOME/Desktop"

# Undo latest batch
.venv/bin/python src/organizer.py --undo

# Auto-watch a folder in the background
.venv/bin/python src/watcher.py --inbox "$HOME/Downloads" --output "$HOME/Desktop"

# Run automated tests
.venv/bin/pytest -v
```

### Offline Ollama Setup (Optional)

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
```

</details>
