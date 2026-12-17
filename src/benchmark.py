"""Reproducible 20-file dual-backend benchmark (100% Offline Ollama vs. Gemini Flash).

Generates a clean, privacy-safe 20-file synthetic benchmark suite spanning PDFs/text,
Word (.docx), Excel (.xlsx), receipt PNG, scenic JPG, video (.mp4), audio (.m4a), and
installer (.dmg), evaluates accuracy + latency for both backends, and writes a crisp
portfolio table to `benchmark_results.md`.

Run with:
    .venv/bin/python src/benchmark.py --backend both
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document
import openpyxl
from PIL import Image, ImageDraw
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import (
    BackendType,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    classify_file,
    is_gemini_configured,
)
from src.reader import load_rules


@dataclass
class BenchmarkCase:
    filename: str
    expected_folder: str
    file_type: str
    path: Path


def _make_receipt_png(path: Path) -> None:
    """Create a realistic synthetic tuition fee payment receipt PNG for multimodal testing."""
    img = Image.new("RGB", (760, 460), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 740, 440), outline=(40, 80, 140), width=3)
    draw.rectangle((20, 20, 740, 85), fill=(30, 65, 125))
    draw.text((45, 42), "IIM AHMEDABAD - ONLINE FEE PAYMENT RECEIPT", fill=(255, 255, 255))
    lines = [
        "Transaction Status:   SUCCESS",
        "Transaction ID:       TXN984512004712",
        "Payment Date:         2024-05-08",
        "Student Name:         Alex Morgan",
        "Programme:            PGP 2024-26 Admission Acceptance Fee",
        "Amount Paid:          INR 100,000.00",
        "Payment Mode:         UPI / HDFC Bank Gateway",
        "Note: Computer-generated payment receipt. No signature required.",
    ]
    y = 115
    for line in lines:
        draw.text((48, y), line, fill=(25, 25, 30))
        y += 38
    img.save(path, format="PNG")


def _make_scenic_sunset_jpg(path: Path) -> None:
    """Create a clean non-face scenic sunset over ocean JPG for visual categorization."""
    w, h = 640, 420
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    # Warm sunset sky gradient
    for y in range(250):
        r = min(255, int(60 + (y / 250) * 195))
        g = min(255, int(35 + (y / 250) * 125))
        b = max(30, int(130 - (y / 250) * 90))
        draw.line([(0, y), (w, y)], fill=(r, g, b))
    # Glowing sun near horizon
    draw.ellipse((265, 165, 375, 275), fill=(255, 230, 120))
    # Dark blue ocean with golden reflection
    for y in range(250, h):
        ratio = (y - 250) / (h - 250)
        draw.line([(0, y), (w, y)], fill=(int(20 + 25 * (1 - ratio)), int(40 + 20 * (1 - ratio)), int(85 + 30 * (1 - ratio))))
    for y in range(255, 390, 8):
        spread = int(45 - (y - 255) * 0.25)
        draw.line([(320 - spread, y), (320 + spread, y)], fill=(255, 200, 90), width=3)
    # Distant mountain silhouettes
    draw.polygon([(0, 250), (130, 195), (250, 250)], fill=(35, 25, 50))
    draw.polygon([(420, 250), (540, 185), (640, 250)], fill=(35, 25, 50))
    img.save(path, format="JPEG", quality=92)


def build_synthetic_dataset(root_dir: Path) -> list[BenchmarkCase]:
    """Generate 20 diverse, realistic, privacy-safe files covering all core routes."""
    root_dir.mkdir(parents=True, exist_ok=True)
    cases: list[BenchmarkCase] = []

    def add_txt(fname: str, content: str, expected: str, ftype: str = "Text/Doc") -> None:
        p = root_dir / fname
        p.write_text(content, encoding="utf-8")
        cases.append(BenchmarkCase(fname, expected, ftype, p))

    def add_docx(fname: str, paragraphs: list[str], expected: str) -> None:
        p = root_dir / fname
        doc = Document()
        for para in paragraphs:
            doc.add_paragraph(para)
        doc.save(p)
        cases.append(BenchmarkCase(fname, expected, "Word (.docx)", p))

    def add_xlsx(fname: str, rows: list[list[str]], expected: str) -> None:
        p = root_dir / fname
        wb = openpyxl.Workbook()
        ws = wb.active
        for row in rows:
            ws.append(row)
        wb.save(p)
        cases.append(BenchmarkCase(fname, expected, "Excel (.xlsx)", p))

    # 1-2. Education Docs / School
    add_txt(
        "scan_001.txt",
        "CENTRAL BOARD OF SECONDARY EDUCATION (CBSE)\nClass X (SSC) Secondary School Examination Marksheet\nYear: 2015\nCandidate: Alex Morgan\nCGPA: 10.0 - PASS",
        "Education Docs/School",
    )
    add_txt(
        "scan_002.txt",
        "CENTRAL BOARD OF SECONDARY EDUCATION (CBSE)\nAll India Senior School Certificate Examination (Class 12 / HSC)\nDate: 2017-05-28\nSubjects: Physics 95, Chemistry 96, Mathematics 98. Result: PASS",
        "Education Docs/School",
    )

    # 3-4. Education Docs / Undergrad
    add_txt(
        "doc_7741.txt",
        "JOINT ENTRANCE EXAMINATION (ADVANCED) 2017\nADMIT CARD & SCORE REPORT\nCandidate: Alex Morgan\nAll India Rank (CRL): 1842\nJoSAA Seat Allocation: IIT Roorkee B.Tech",
        "Education Docs/Undergrad",
    )
    add_docx(
        "degree_main.docx",
        [
            "INDIAN INSTITUTE OF TECHNOLOGY ROORKEE",
            "DEGREE CERTIFICATE",
            "This is to certify that Alex Morgan has been awarded the degree of Bachelor of Technology.",
            "Date of Convocation: 2021-09-11",
        ],
        "Education Docs/Undergrad",
    )

    # 5-6. Education Docs / MBA
    add_txt(
        "23160001.txt",
        "COMMON ADMISSION TEST 2023 (CAT 2023) SCORE CARD\nIndian Institutes of Management\nDate: 2023-12-12\nOverall Percentile: 99.62",
        "Education Docs/MBA",
    )
    add_docx(
        "offer_mba.docx",
        [
            "INDIAN INSTITUTE OF MANAGEMENT AHMEDABAD (IIMA)",
            "Offer of Admission - Post Graduate Programme in Management (PGP 2024-26)",
            "Date: 2024-04-26",
            "We are pleased to offer you admission to the MBA PGP programme.",
        ],
        "Education Docs/MBA",
    )

    # 7. Education Docs / Other
    add_txt(
        "loan_form_scan.txt",
        "STATE BANK OF INDIA (SBI) SCHOLAR EDUCATION LOAN APPLICATION FORM\nDate: 2024-05-21\nCourse: MBA PGP 2024-26\nLoan Amount Requested: INR 25,00,000",
        "Education Docs/Other",
    )

    # 8-9. Job Docs / Payslips
    add_xlsx(
        "pay_apr_2024.xlsx",
        [
            ["Quadrillion Finance Private Limited (Slice)", "Monthly Salary Payslip"],
            ["Pay Period", "April 2024 (2024-04)"],
            ["Basic Salary", "120000"],
            ["Provident Fund Deduction", "1800"],
            ["Net Pay Credited", "145000 INR"],
        ],
        "Job Docs/Payslips",
    )
    add_txt(
        "fnf_slip.txt",
        "EXL / Inductis (India) Private Limited\nFull and Final Settlement Payslip\nDate: 2024-04-26\nLeave Encashment: 32000 INR\nNet Settlement Payable: 118500 INR",
        "Job Docs/Payslips",
    )

    # 10-11. Job Docs / Tax & EPFO
    add_txt(
        "pf_statement.txt",
        "EMPLOYEES PROVIDENT FUND ORGANISATION (EPFO)\nMember Passbook Statement - Financial Year 2024-25\nEmployer: Quadrillion Finance Private Limited\nDate: 2025-03-18",
        "Job Docs/Tax & EPFO",
    )
    add_xlsx(
        "tax_fy24.xlsx",
        [
            ["FORM 16 / Income Tax Computation Statement"],
            ["Assessment Year", "2024-25"],
            ["Employer", "Inductis India Pvt Ltd"],
            ["Total Taxable Income", "1850000"],
            ["TDS Deducted", "312000"],
        ],
        "Job Docs/Tax & EPFO",
    )

    # 12-13. Job Docs / Offers & Letters
    add_docx(
        "343999.docx",
        [
            "PricewaterhouseCoopers Services LLP (PwC)",
            "Summer Internship Offer Letter",
            "Date: 2025-03-17",
            "We are delighted to offer you a Summer Intern position at PwC.",
        ],
        "Job Docs/Offers & Letters",
    )
    add_txt(
        "exit_letter.txt",
        "Inductis (India) Private Limited (EXL)\nRELIEVING AND EXPERIENCE LETTER\nDate: 2024-06-19\nThis is to certify that Alex Morgan was employed with us and is relieved of duties.",
        "Job Docs/Offers & Letters",
    )

    # 14. IDs
    add_txt(
        "id_scan_04.txt",
        "INCOME TAX DEPARTMENT - GOVT. OF INDIA\nPERMANENT ACCOUNT NUMBER (PAN) CARD\nName: Alex Morgan\nDate of Birth: 1998-09-27\nIssued: 2019-06-10",
        "IDs",
    )

    # 15. Mixed Receipts (Visual PNG receipt!)
    receipt_png = root_dir / "Screenshot 2024-05-08 at 4.10.22 PM.png"
    _make_receipt_png(receipt_png)
    cases.append(BenchmarkCase(receipt_png.name, "Mixed Receipts", "PNG Receipt (Vision)", receipt_png))

    # 16. Tickets & Travel
    add_txt(
        "booking_9921.txt",
        "INDIGO AIRLINES E-TICKET & BOARDING PASS\nFlight: 6E-2145 Bengaluru (BLR) to Ahmedabad (AMD)\nTravel Date: 2024-06-22\nPNR: X9K4LP - Confirmed",
        "Tickets & Travel",
    )

    # 17. Images / Cinematic Images (Visual JPG!)
    scenic_jpg = root_dir / "IMG_8821_2025-08-12.jpg"
    _make_scenic_sunset_jpg(scenic_jpg)
    cases.append(BenchmarkCase(scenic_jpg.name, "Images/Cinematic Images", "JPG Photo (Vision)", scenic_jpg))

    # 18-20. Deterministic media & utility routes (0ms, zero AI cost)
    mp4 = root_dir / "Product_Demo_2025-11-10.mp4"
    mp4.write_bytes(b"synthetic mp4 payload")
    cases.append(BenchmarkCase(mp4.name, "Videos", "Video (.mp4)", mp4))

    m4a = root_dir / "Voice_Memo_2025-11-12.m4a"
    m4a.write_bytes(b"synthetic m4a payload")
    cases.append(BenchmarkCase(m4a.name, "Audio", "Audio (.m4a)", m4a))

    dmg = root_dir / "Ollama_Setup_2025-12-01.dmg"
    dmg.write_bytes(b"synthetic dmg payload")
    cases.append(BenchmarkCase(dmg.name, "Installers", "Installer (.dmg)", dmg))

    return cases


def run_benchmark_for_backend(
    cases: list[BenchmarkCase],
    *,
    backend: BackendType,
    model: str | None = None,
    rules: dict[str, Any],
) -> dict[str, Any]:
    """Run all 20 benchmark cases against one backend and collect accuracy & latency stats."""
    active_model = model or (DEFAULT_GEMINI_MODEL if backend == "gemini" else DEFAULT_OLLAMA_MODEL)
    rows: list[dict[str, Any]] = []
    correct = 0
    total_sec = 0.0
    ai_times: list[float] = []
    det_times: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        pairs = classify_file(case.path, rules=rules, backend=backend, model=active_model, enable_vision=True)
        elapsed = time.perf_counter() - t0
        total_sec += elapsed

        _, cls = pairs[0]
        is_ok = cls.category == case.expected_folder
        if is_ok:
            correct += 1

        if cls.routing_method == "deterministic":
            det_times.append(elapsed)
        else:
            ai_times.append(elapsed)

        rows.append(
            {
                "filename": case.filename,
                "file_type": case.file_type,
                "expected": case.expected_folder,
                "predicted": cls.category,
                "clean_filename": cls.clean_filename,
                "confidence": cls.confidence,
                "route": cls.routing_method,
                "elapsed_sec": round(elapsed, 2),
                "correct": is_ok,
            }
        )

    return {
        "backend": backend,
        "model": active_model,
        "total": len(cases),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(cases)), 1),
        "total_sec": round(total_sec, 2),
        "avg_sec": round(total_sec / max(1, len(cases)), 2),
        "avg_ai_sec": round(sum(ai_times) / max(1, len(ai_times)), 2) if ai_times else 0.0,
        "avg_det_ms": round(1000.0 * sum(det_times) / max(1, len(det_times)), 1) if det_times else 0.0,
        "cloud_bytes": "0 bytes (100% Offline)" if backend == "ollama" else "API JSON + compact previews",
        "rows": rows,
    }


def write_markdown_report(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save clean Markdown benchmark report suitable for README.md."""
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Smart Folder Organizer — 20-File Benchmark Results",
        "",
        f"*Generated: {now} | Dataset: 20 diverse synthetic files (Text/Docs, Word `.docx`, Excel `.xlsx`, PNG Receipt, Scenic JPG, `.mp4`, `.m4a`, `.dmg`)*",
        "",
        "## Summary Comparison",
        "",
        "| Backend | Model | Accuracy | Avg Time / File | Avg AI File | Avg Deterministic File | Cloud Data Sent |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for res in results:
        lines.append(
            f"| **{res['backend'].capitalize()}** | `{res['model']}` | "
            f"**{res['correct']}/{res['total']} ({res['accuracy_pct']}%)** | "
            f"{res['avg_sec']}s | {res['avg_ai_sec']}s | {res['avg_det_ms']} ms | {res['cloud_bytes']} |"
        )

    for res in results:
        lines.extend(
            [
                "",
                f"## Detailed Results — {res['backend'].capitalize()} (`{res['model']}`)",
                "",
                "| # | Input File | Type | Expected Folder | Predicted Folder | Proposed Filename | Time | Match |",
                "|---:|---|---|---|---|---|---:|:---:|",
            ]
        )
        for idx, row in enumerate(res["rows"], start=1):
            mark = "✅" if row["correct"] else "❌"
            lines.append(
                f"| {idx} | `{row['filename']}` | {row['file_type']} | `{row['expected']}` | "
                f"`{row['predicted']}` | `{row['clean_filename']}` | {row['elapsed_sec']}s | {mark} |"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible 20-file Smart Folder Organizer benchmark.")
    parser.add_argument("--backend", choices=["gemini", "ollama", "both"], default="both")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "benchmark_results.md"))
    args = parser.parse_args()

    console = Console()
    rules = load_rules()
    tmp_dir = Path(tempfile.mkdtemp(prefix="sfo_benchmark_"))
    cases = build_synthetic_dataset(tmp_dir)
    console.print(f"[cyan]Generated {len(cases)} synthetic benchmark files in {tmp_dir}[/cyan]")

    backends: list[BackendType] = []
    if args.backend in ("gemini", "both"):
        if is_gemini_configured():
            backends.append("gemini")
        else:
            console.print("[yellow]Skipping Gemini (GEMINI_API_KEY not configured).[/yellow]")
    if args.backend in ("ollama", "both"):
        backends.append("ollama")

    all_results: list[dict[str, Any]] = []
    for backend in backends:
        console.print(f"\n[bold]Running 20-file benchmark on backend={backend}...[/bold]")
        res = run_benchmark_for_backend(cases, backend=backend, rules=rules)
        all_results.append(res)

        table = Table(title=f"Benchmark Summary — {backend.upper()} ({res['model']})")
        table.add_column("Metric", style="bold")
        table.add_column("Value", style="green")
        table.add_row("Accuracy", f"{res['correct']}/{res['total']} ({res['accuracy_pct']}%)")
        table.add_row("Total Time", f"{res['total_sec']}s")
        table.add_row("Avg Time / File", f"{res['avg_sec']}s (AI: {res['avg_ai_sec']}s, Det: {res['avg_det_ms']}ms)")
        table.add_row("Cloud Data", res["cloud_bytes"])
        console.print(table)

    out_path = Path(args.out)
    write_markdown_report(all_results, out_path)
    console.print(f"\n[bold green]Saved benchmark report to {out_path}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
