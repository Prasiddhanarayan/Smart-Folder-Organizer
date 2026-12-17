# Smart Folder Organizer — 20-File Benchmark Results

*Generated: 2026-12-17 16:22 | Dataset: 20 diverse synthetic files (Text/Docs, Word `.docx`, Excel `.xlsx`, PNG Receipt, Scenic JPG, `.mp4`, `.m4a`, `.dmg`)*

## Summary Comparison

| Backend | Model | Accuracy | Avg Time / File | Avg AI File | Avg Deterministic File | Cloud Data Sent |
|---|---|---:|---:|---:|---:|---|
| **Gemini** | `gemini-3.5-flash-lite` | **19/20 (95.0%)** | 4.29s | 5.04s | 7.1 ms | API JSON + compact previews |
| **Ollama** | `qwen2.5:3b` | **18/20 (90.0%)** | 5.11s | 6.01s | 6.9 ms | 0 bytes (100% Offline) |

## Detailed Results — Gemini (`gemini-3.5-flash-lite`)

| # | Input File | Type | Expected Folder | Predicted Folder | Proposed Filename | Time | Match |
|---:|---|---|---|---|---|---:|:---:|
| 1 | `scan_001.txt` | Text/Doc | `Education Docs/School` | `Education Docs/School` | `Prasiddha_Class_10_Marksheet_2015.txt` | 6.76s | ✅ |
| 2 | `scan_002.txt` | Text/Doc | `Education Docs/School` | `Education Docs/School` | `Prasiddha_Class_12_Marksheet_2017-05-28.txt` | 1.1s | ✅ |
| 3 | `doc_7741.txt` | Text/Doc | `Education Docs/Undergrad` | `Education Docs/Undergrad` | `Prasiddha_JEE_Advanced_Scorecard_2017.txt` | 1.33s | ✅ |
| 4 | `degree_main.docx` | Word (.docx) | `Education Docs/Undergrad` | `Education Docs/Undergrad` | `Prasiddha_IIT_Roorkee_Degree_2021-09-11.docx` | 1.13s | ✅ |
| 5 | `23160001.txt` | Text/Doc | `Education Docs/MBA` | `Education Docs/MBA` | `Prasiddha_CAT_Scorecard_2023-12-12.txt` | 0.92s | ✅ |
| 6 | `offer_mba.docx` | Word (.docx) | `Education Docs/MBA` | `Education Docs/MBA` | `IIMA_Admission_Offer_2024-04-26.docx` | 49.36s | ✅ |
| 7 | `loan_form_scan.txt` | Text/Doc | `Education Docs/Other` | `Mixed Receipts` | `SBI_Education_Loan_Form_2024-05-21.txt` | 6.31s | ❌ |
| 8 | `pay_apr_2024.xlsx` | Excel (.xlsx) | `Job Docs/Payslips` | `Job Docs/Payslips` | `Slice_Payslip_2024-04.xlsx` | 1.27s | ✅ |
| 9 | `fnf_slip.txt` | Text/Doc | `Job Docs/Payslips` | `Job Docs/Payslips` | `EXL_Settlement_Payslip_2024-04-26.txt` | 1.13s | ✅ |
| 10 | `pf_statement.txt` | Text/Doc | `Job Docs/Tax & EPFO` | `Job Docs/Tax & EPFO` | `Slice_EPFO_Passbook_2025-03-18.txt` | 6.24s | ✅ |
| 11 | `tax_fy24.xlsx` | Excel (.xlsx) | `Job Docs/Tax & EPFO` | `Job Docs/Tax & EPFO` | `EXL_Form_16_2024.xlsx` | 1.46s | ✅ |
| 12 | `343999.docx` | Word (.docx) | `Job Docs/Offers & Letters` | `Job Docs/Offers & Letters` | `PwC_Internship_Offer_2025-03-17.docx` | 1.31s | ✅ |
| 13 | `exit_letter.txt` | Text/Doc | `Job Docs/Offers & Letters` | `Job Docs/Offers & Letters` | `EXL_Relieving_Letter_2024-06-19.txt` | 1.33s | ✅ |
| 14 | `id_scan_04.txt` | Text/Doc | `IDs` | `IDs` | `Prasiddha_PAN_Card_2019-06-10.txt` | 1.33s | ✅ |
| 15 | `Screenshot 2024-05-08 at 4.10.22 PM.png` | PNG Receipt (Vision) | `Mixed Receipts` | `Mixed Receipts` | `IIMA_Fee_Receipt_2024-05-08.png` | 1.78s | ✅ |
| 16 | `booking_9921.txt` | Text/Doc | `Tickets & Travel` | `Tickets & Travel` | `Indigo_Flight_Ticket_2024-06-22.txt` | 1.61s | ✅ |
| 17 | `IMG_8821_2025-08-12.jpg` | JPG Photo (Vision) | `Images/Cinematic Images` | `Images/Cinematic Images` | `Digital_Sunset_Mountains_Wallpaper_2025-08-12.jpg` | 1.33s | ✅ |
| 18 | `Product_Demo_2025-11-10.mp4` | Video (.mp4) | `Videos` | `Videos` | `Product_Demo_2025-11-10.mp4` | 0.01s | ✅ |
| 19 | `Voice_Memo_2025-11-12.m4a` | Audio (.m4a) | `Audio` | `Audio` | `Voice_Memo_2025-11-12.m4a` | 0.01s | ✅ |
| 20 | `Ollama_Setup_2025-12-01.dmg` | Installer (.dmg) | `Installers` | `Installers` | `Ollama_Setup_2025-12-01.dmg` | 0.01s | ✅ |

## Detailed Results — Ollama (`qwen2.5:3b`)

| # | Input File | Type | Expected Folder | Predicted Folder | Proposed Filename | Time | Match |
|---:|---|---|---|---|---|---:|:---:|
| 1 | `scan_001.txt` | Text/Doc | `Education Docs/School` | `Education Docs/School` | `CBSE_SSC_Marksheet_Alex_Morgan_10_0_PASS_20_2015.txt` | 4.63s | ✅ |
| 2 | `scan_002.txt` | Text/Doc | `Education Docs/School` | `Needs_Review` | `scan_002.txt` | 3.64s | ❌ |
| 3 | `doc_7741.txt` | Text/Doc | `Education Docs/Undergrad` | `Education Docs/Undergrad` | `EXL_JEE_Advanced_Admit_Card_Alex_Morgan_R18_2017.txt` | 3.01s | ✅ |
| 4 | `degree_main.docx` | Word (.docx) | `Education Docs/Undergrad` | `Education Docs/Undergrad` | `IIT_Roorkee_BTech_Degree_Alex_Morgan_11_2021.docx` | 3.04s | ✅ |
| 5 | `23160001.txt` | Text/Doc | `Education Docs/MBA` | `Education Docs/MBA` | `Prasiddha_CAT_Scorecard_Overall_Percentile_2023.txt` | 2.64s | ✅ |
| 6 | `offer_mba.docx` | Word (.docx) | `Education Docs/MBA` | `Education Docs/MBA` | `Prasiddha_IIMA_Offer_MBA_PGP_Admission_O_2024.docx` | 2.8s | ✅ |
| 7 | `loan_form_scan.txt` | Text/Doc | `Education Docs/Other` | `Education Docs/Other` | `EXL_SBI_MBA_PGP_Loan_Form_20240521_2026-12-17.txt` | 2.95s | ✅ |
| 8 | `pay_apr_2024.xlsx` | Excel (.xlsx) | `Job Docs/Payslips` | `Job Docs/Payslips` | `EXL_Monthly_Pay_2024-04.xlsx` | 2.82s | ✅ |
| 9 | `fnf_slip.txt` | Text/Doc | `Job Docs/Payslips` | `Job Docs/Payslips` | `EXL_Full_Final_Settlement_Payslip_26_2024.txt` | 3.32s | ✅ |
| 10 | `pf_statement.txt` | Text/Doc | `Job Docs/Tax & EPFO` | `Job Docs/Tax & EPFO` | `PwC_Employee_EPFO_Passbook_Statement_FY2024_25_2024.txt` | 2.97s | ✅ |
| 11 | `tax_fy24.xlsx` | Excel (.xlsx) | `Job Docs/Tax & EPFO` | `Job Docs/Tax & EPFO` | `Tax_FY24_Computation_EXL_xlsx_date_2026-12-17.xlsx` | 3.18s | ✅ |
| 12 | `343999.docx` | Word (.docx) | `Job Docs/Offers & Letters` | `Job Docs/Offers & Letters` | `EXL_Pwc_Summer_Internship_Offer_17_2025.docx` | 3.04s | ✅ |
| 13 | `exit_letter.txt` | Text/Doc | `Job Docs/Offers & Letters` | `Job Docs/Offers & Letters` | `EXL_RELIEVING_LETTER_19_Alex_Morgan_2024.txt` | 2.9s | ✅ |
| 14 | `id_scan_04.txt` | Text/Doc | `IDs` | `IDs` | `Prasiddha_PAN_Card_10_Alex_Morgan_ID_Sc_2019.txt` | 2.9s | ✅ |
| 15 | `Screenshot 2024-05-08 at 4.10.22 PM.png` | PNG Receipt (Vision) | `Mixed Receipts` | `Mixed Receipts` | `EXL_IIMA_Fee_Receipt_2024-05-08.png` | 27.01s | ✅ |
| 16 | `booking_9921.txt` | Text/Doc | `Tickets & Travel` | `Job Docs/Tax & EPFO` | `INDIGO_Airline_Boarding_Pass_20240622_2026-12-17.txt` | 4.91s | ❌ |
| 17 | `IMG_8821_2025-08-12.jpg` | JPG Photo (Vision) | `Images/Cinematic Images` | `Images/Cinematic Images` | `Prasiddha_Cinematic_Photo_2025-08-12.jpg` | 26.46s | ✅ |
| 18 | `Product_Demo_2025-11-10.mp4` | Video (.mp4) | `Videos` | `Videos` | `Product_Demo_2025-11-10.mp4` | 0.01s | ✅ |
| 19 | `Voice_Memo_2025-11-12.m4a` | Audio (.m4a) | `Audio` | `Audio` | `Voice_Memo_2025-11-12.m4a` | 0.01s | ✅ |
| 20 | `Ollama_Setup_2025-12-01.dmg` | Installer (.dmg) | `Installers` | `Installers` | `Ollama_Setup_2025-12-01.dmg` | 0.0s | ✅ |
