"""Build the HighwayEnv-SQE defect log spreadsheet from the files in docs_sqe/defects.

Run from the project root, after reproduce_found_defects.py:
    python scripts_sqe/build_defect_log.py

Inputs (docs_sqe/defects/):
    defect_metadata.csv      one row per defect: classification, subset, test, discovery, code location
    defect_NNN_output.txt    reproduction output written by reproduce_found_defects.py
    other_findings.csv       findings that are not logged as defects
Output:
    docs_sqe/defects/HighwayEnv_Defect_Log.xlsx  (sheets: Defects, Summary, Other Findings, Dropdown options)

To add or change a defect, edit defect_metadata.csv (and add its reproduction to
reproduce_found_defects.py), then run this script again.
"""
import csv
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

DEFECTS_DIR = Path("docs_sqe") / "defects"
OUTPUT = DEFECTS_DIR / "HighwayEnv_Defect_Log.xlsx"

CHOICES = {
    "Environment": ["Highway", "Merge", "Both"],
    "Basis": ["Black Box", "White Box"],
    "ODC Type": ["Checking", "Algorithm", "Assignment", "Interface", "Function",
                             "Timing/Serialization", "Build/Package/Merge", "Documentation"],
    "Failure Mode": ["Crash", "Misleading error", "Silent"],
    "Technique": ["Partition", "Partition (multi-variable)", "Boundary", "FSM"],
}
REPRO_COLUMNS = ["Input", "Expected", "Observed", "Reproduced", "Platform", "Commit", "Reproduction File"]
WIDTHS = {"ID": 7, "Defect": 42, "Environment": 12, "Basis": 11, "ODC Type": 14,
          "Failure Mode": 13, "Technique": 15, "Subset": 9, "Test": 36, "How Discovered": 40,
          "Date Discovered": 12, "Code Location": 36, "Input": 36, "Expected": 32, "Observed": 48, "Reproduced": 18,
          "Platform": 30, "Commit": 10, "Reproduction File": 24}

HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
WRAP_TOP = Alignment(wrap_text=True, vertical="top")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def parse_output(path):
    """Header fields and a one-line observed summary from a defect_NNN_output.txt file."""
    text = path.read_text(encoding="utf-8")
    head, _, observed = text.partition("Observed:\n")
    fields = dict(re.findall(r"^(\w+):\s+(.*)$", head, flags=re.M))
    lines = [line.strip() for line in observed.splitlines() if line.strip()]
    if any(line.startswith("Traceback") for line in lines):
        summary = lines[-1]                      # the exception that was raised
    else:
        summary = "; ".join(lines)
    return {
        "Input": fields.get("Input", ""),
        "Expected": fields.get("Expected", ""),
        "Observed": summary,
        "Reproduced": fields.get("Generated", ""),
        "Platform": fields.get("Platform", ""),
        "Commit": fields.get("Commit", "")[:7],
        "Reproduction File": path.name,
    }


def style_header(ws, widths):
    for cell in ws[1]:
        cell.font, cell.fill, cell.alignment = HEADER_FONT, HEADER_FILL, WRAP_TOP
        ws.column_dimensions[cell.column_letter].width = widths.get(cell.value, 20)


def defects_sheet(wb, metadata):
    ws = wb.active
    ws.title = "Defects"
    header = metadata[0] + REPRO_COLUMNS
    ws.append(header)
    for row in metadata[1:]:
        output = DEFECTS_DIR / f"defect_{row[0][1:]}_output.txt"
        repro = parse_output(output) if output.exists() else {"Observed": "(no reproduction file)"}
        ws.append(row + [repro.get(c, "") for c in REPRO_COLUMNS])
    style_header(ws, WIDTHS)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = WRAP_TOP
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions

    options = wb.create_sheet("Dropdown options")
    for col, (name, values) in enumerate(CHOICES.items(), start=1):
        letter = get_column_letter(col)
        options.cell(row=1, column=col, value=name).font = Font(bold=True)
        for r, value in enumerate(values, start=2):
            options.cell(row=r, column=col, value=value)
        target = get_column_letter(header.index(name) + 1)
        dv = DataValidation(type="list", allow_blank=True,
                            formula1=f"='Dropdown options'!${letter}$2:${letter}${len(values) + 1}")
        dv.add(f"{target}2:{target}200")
        ws.add_data_validation(dv)
        options.column_dimensions[letter].width = 24
    return header


def summary_sheet(wb, header):
    ws = wb.create_sheet("Summary", 1)
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 10
    ws.append(["Total defects", "=COUNTA(Defects!A2:A200)"])
    ws["A1"].font = Font(bold=True)
    for name, values in CHOICES.items():
        col = get_column_letter(header.index(name) + 1)
        ws.append([])
        ws.append([name, "Count"])
        for cell in ws[ws.max_row]:
            cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        for value in values:
            ws.append([value, f'=COUNTIF(Defects!{col}2:{col}200,"{value}")'])


def findings_sheet(wb, rows):
    ws = wb.create_sheet("Other Findings", 2)
    for row in rows:
        ws.append(row)
    style_header(ws, {"Finding": 60, "How Discovered": 45, "Severity": 28})
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = WRAP_TOP


def main():
    metadata = read_csv(DEFECTS_DIR / "defect_metadata.csv")
    # Older metadata files call the column "ODC Type (suggested)"; display it as "ODC Type".
    metadata[0] = ["ODC Type" if name == "ODC Type (suggested)" else name for name in metadata[0]]
    wb = Workbook()
    header = defects_sheet(wb, metadata)
    summary_sheet(wb, header)
    findings = DEFECTS_DIR / "other_findings.csv"
    if findings.exists():
        findings_sheet(wb, read_csv(findings))
    wb.save(OUTPUT)
    print(f"Wrote {OUTPUT} ({len(metadata) - 1} defects)")


if __name__ == "__main__":
    main()
