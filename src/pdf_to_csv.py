"""
Step 0: PDF / DOCX / TXT resumes -> CSV with one row per file (doc_id, text, source_file).

    python -m src.pdf_to_csv --input CV.pdf --output data/raw/cv.csv
    python -m src.pdf_to_csv --input resumes_folder/ --output data/raw/resumes.csv
    python -m src.pdf_to_csv --input CV.pdf --output cv.csv --split-columns

Reading order:
  default          row by row across the page. Good for "label : values" tables
                   ("Databases:  PostgreSQL, SQL") and one-column resumes.
  --split-columns  for resumes with a sidebar: finds the empty vertical strip
                   between two columns and reads the left column, then the right.

Scanned PDFs (images without a text layer) give empty text; they are reported
as status "no_text_layer" and need OCR, which this script does not do.

doc_id is a running number, not the file name: file names often contain the
person's name ("CV_Ivan_Ivanov.pdf"). The file name is kept in a separate
column so you can trace problems, and must be dropped before sharing data.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

SUPPORTED = {".pdf", ".docx", ".txt"}


def _column_gap(words, width):
    """x position of the widest empty vertical strip in the middle of the page."""
    lo, hi = int(width * 0.2), int(width * 0.8)
    covered = [False] * (int(width) + 1)
    for w in words:
        # words are relative to the page's left edge, like `width`
        for x in range(max(0, int(w["x0"])), min(int(w["x1"]) + 1, len(covered))):
            covered[x] = True
    best, start, best_mid = 0, None, None
    for x in range(lo, hi):
        if not covered[x]:
            start = x if start is None else start
            if x - start + 1 > best:
                best, best_mid = x - start + 1, (start + x) // 2
        else:
            start = None
    return best_mid if best >= 12 else None  # at least ~12pt of white space


NOT_NAMES = {"resume", "cv", "curriculum", "vitae", "резюме", "түйіндеме", "canva", "microsoft",
             "word", "user", "admin", "owner", "new", "document", "untitled", "copy", "final"}


def pdf_name_hints(path: Path) -> str:
    """Words from the PDF's Title/Author metadata (Canva and Word often put the
    person's name there). Used ONLY by anonymize.py to find the name in the
    text, then dropped."""
    import pdfplumber

    try:
        with pdfplumber.open(path) as pdf:
            meta = pdf.metadata or {}
    except Exception:  # noqa: BLE001
        return ""
    words = []
    for key in ("Title", "Author"):
        for w in re.findall(r"[^\W\d_]{3,}", str(meta.get(key, ""))):
            if w.lower() not in NOT_NAMES:
                words.append(w)
    return " ".join(dict.fromkeys(words))


def read_pdf(path: Path, split_columns: bool = False) -> str:
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            if split_columns:
                words = page.extract_words()
                gap = _column_gap(words, page.width) if words else None
                if gap:
                    # use the page's own bbox: PDFs from Canva etc. do not start at (0, 0)
                    x0, top, x1, bottom = page.bbox
                    cut = x0 + gap
                    left = page.crop((x0, top, cut, bottom)).extract_text(x_tolerance=1.5) or ""
                    right = page.crop((cut, top, x1, bottom)).extract_text(x_tolerance=1.5) or ""
                    pages.append(left + "\n\n" + right)
                    continue
            pages.append(page.extract_text(x_tolerance=1.5) or "")
    return "\n\n".join(pages)


def read_docx(path: Path) -> str:
    from docx import Document  # pip install python-docx

    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text for c in row.cells))
    return "\n".join(parts)


def read_any(path: Path, split_columns: bool = False) -> tuple[str, str]:
    try:
        ext = path.suffix.lower()
        if ext == ".pdf":
            text = read_pdf(path, split_columns)
        elif ext == ".docx":
            text = read_docx(path)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - reported per file
        return "", f"error:{type(exc).__name__}: {exc}"
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not text:
        return "", "no_text_layer" if path.suffix.lower() == ".pdf" else "empty"
    return text, "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="a file or a folder")
    p.add_argument("--output", required=True)
    p.add_argument("--split-columns", action="store_true")
    a = p.parse_args()

    src = Path(a.input)
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in SUPPORTED) if src.is_dir() else [src]
    rows = []
    for i, f in enumerate(files):
        text, status = read_any(f, a.split_columns)
        rows.append({"doc_id": f"doc_{i:05d}", "text": text, "read_status": status,
                     "source_file": f.name,
                     "name_hints": pdf_name_hints(f) if f.suffix.lower() == ".pdf" else ""})
    df = pd.DataFrame(rows)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False)
    print(f"{len(df)} files -> {a.output}")
    print(df["read_status"].value_counts().to_string())
    print("NOTE: this file still contains personal data (source_file, name_hints, text).")
    print("      Run src.anonymize next; it uses and then drops name_hints.")


if __name__ == "__main__":
    main()
