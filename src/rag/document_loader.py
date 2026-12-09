'''Document loader for the RAG component.

Supported formats: .txt, .pdf, .docx (plain text extraction only).
Metadata includes:
- source_path: absolute path to the file
- title: first non‑empty line (or filename stem)
- organization: inferred from filename if it contains NDMA, IMD, or OSDMA
- publication_date: parsed from a YYYY‑MM‑DD pattern in the file (if any)
- retrieval_date: auto‑filled with today’s ISO date
- url: optional (None for local files)
''' 

import re
from pathlib import Path
from datetime import date
from typing import List, Dict, Any

try:
    import fitz  # PyMuPDF for PDF extraction (optional)
except Exception:
    fitz = None

try:
    import docx2txt  # DOCX extraction (optional)
except Exception:
    docx2txt = None


def _extract_text(file_path: Path) -> str:
    """Return plain text from a supported file.
    Falls back to reading the file as UTF‑8 for unknown extensions.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".pdf" and fitz:
        doc = fitz.open(file_path)
        return "\n".join([page.get_text() for page in doc])
    if suffix == ".docx" and docx2txt:
        return docx2txt.process(str(file_path))
    # .txt or fallback
    return file_path.read_text(encoding="utf-8", errors="ignore")


def _infer_organization(name: str) -> str:
    name = name.lower()
    if "ndma" in name:
        return "NDMA"
    if "imd" in name:
        return "IMD"
    if "osdma" in name:
        return "OSDMA"
    return "Unknown"


def _find_date(text: str) -> str:
    # simple YYYY‑MM‑DD search
    match = re.search(r"(20\d{2}[-/]\d{2}[-/]\d{2})", text)
    return match.group(1) if match else ""  # empty if not found


def load_documents(root_dir: Path) -> List[Dict[str, Any]]:
    """Recursively load all supported documents under *root_dir*.
    Returns a list of dictionaries with keys ``text`` and ``metadata``.
    """
    docs = []
    for file_path in root_dir.rglob("*.*"):
        if file_path.suffix.lower() not in {".txt", ".pdf", ".docx"}:
            continue
        raw_text = _extract_text(file_path)
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        title = lines[0] if lines else file_path.stem
        organization = _infer_organization(file_path.name)
        publication_date = _find_date(raw_text)
        metadata = {
            "source_path": str(file_path),
            "title": title,
            "organization": organization,
            "publication_date": publication_date,
            "retrieval_date": date.today().isoformat(),
            "url": None,
            "version": "1.0",
        }
        docs.append({"text": raw_text, "metadata": metadata})
    return docs
