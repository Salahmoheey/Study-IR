"""
Lecture Loader for Nova IR System.

Reads course material (PDF, PPTX, DOCX, TXT, MD) and turns it into small
searchable "chunks". Every chunk remembers WHERE it came from (file + page /
slide / section) so the UI can tell the student exactly which lecture and
which page answers their question.
"""

import json
import os
import re
from typing import Any, Dict, List, Tuple

SUPPORTED_EXTENSIONS = (".pdf", ".pptx", ".docx", ".txt", ".md")

# Chunking parameters (in words)
MAX_CHUNK_WORDS = 180      # long pages are split into windows of this size
CHUNK_OVERLAP_WORDS = 30   # overlap between consecutive windows
MIN_CHUNK_WORDS = 5        # ignore near-empty pages (e.g. a title-only slide)


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------
def _clean(text: str) -> str:
    """Normalize whitespace and repair PDF hyphenation (inter-\\nnet -> internet)."""
    if not text:
        return ""
    text = text.replace("\u00ad", "")                 # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # hyphenated line breaks
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _split_long_text(text: str) -> List[str]:
    """Split a long text into overlapping word windows."""
    words = text.split()
    if len(words) <= MAX_CHUNK_WORDS:
        return [text]
    step = MAX_CHUNK_WORDS - CHUNK_OVERLAP_WORDS
    windows = []
    for start in range(0, len(words), step):
        window = words[start:start + MAX_CHUNK_WORDS]
        windows.append(" ".join(window))
        if start + MAX_CHUNK_WORDS >= len(words):
            break
    return windows


# ----------------------------------------------------------------------------
# OCR for slides that are pictures (no text layer).
# Results are cached in materials/.ocr_cache/<file>.json, so OCR runs only once.
# Needs:  pip install rapidocr-onnxruntime pypdfium2      (optional)
# ----------------------------------------------------------------------------
MIN_TEXT_WORDS_PER_PAGE = 8


def _ocr_cache_path(path: str) -> str:
    folder = os.path.join(os.path.dirname(path), ".ocr_cache")
    return os.path.join(folder, os.path.basename(path) + ".json")


def _load_ocr_cache(path: str) -> Dict[str, str]:
    try:
        with open(_ocr_cache_path(path), "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("size") == os.path.getsize(path):
            return data.get("pages", {})
    except Exception:
        pass
    return {}


def _save_ocr_cache(path: str, pages: Dict[str, str]) -> None:
    cache_file = _ocr_cache_path(path)
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump({"size": os.path.getsize(path), "pages": pages}, f, ensure_ascii=False, indent=1)


def ocr_pdf_pages(path: str, page_numbers: List[int]) -> Dict[str, str]:
    """OCR the given 1-based pages. Returns {} if the OCR packages are not installed."""
    try:
        import numpy as np
        import pypdfium2 as pdfium
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return {}
    engine, pdf, out = RapidOCR(), pdfium.PdfDocument(path), {}
    for n in page_numbers:
        image = np.array(pdf[n - 1].render(scale=2).to_pil().convert("RGB"))
        result, _ = engine(image)
        out[str(n)] = "\n".join(r[1] for r in (result or []))
    return out


# ----------------------------------------------------------------------------
# Per-format extractors: each returns a list of (location_label, text)
# ----------------------------------------------------------------------------
def _extract_pdf(path: str) -> List[Tuple[str, str]]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    texts: List[str] = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")

    # pages without a text layer -> OCR (cached)
    empty = [i for i, t in enumerate(texts, start=1) if len(t.split()) < MIN_TEXT_WORDS_PER_PAGE]
    if empty:
        cache = _load_ocr_cache(path)
        missing = [n for n in empty if str(n) not in cache]
        if missing:
            new = ocr_pdf_pages(path, missing)
            if new:
                cache.update(new)
                _save_ocr_cache(path, cache)
        for n in empty:
            if cache.get(str(n)):
                texts[n - 1] = (texts[n - 1] + "\n" + cache[str(n)]).strip()
    return [(f"Page {i}", t) for i, t in enumerate(texts, start=1)]


def _extract_pptx(path: str) -> List[Tuple[str, str]]:
    from pptx import Presentation

    prs = Presentation(path)
    slides = []
    for i, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = "".join(run.text for run in para.runs).strip()
                    if line:
                        parts.append(line)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(notes)
        slides.append((f"Slide {i}", "\n".join(parts)))
    return slides


def _extract_docx(path: str) -> List[Tuple[str, str]]:
    from docx import Document

    doc = Document(path)
    sections: List[Tuple[str, List[str]]] = [("Start", [])]
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading") or style == "title":
            sections.append((text[:60], []))
        else:
            sections[-1][1].append(text)
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            sections[-1][1].append("\n".join(rows))
    return [(f"Section: {name}", "\n".join(body)) for name, body in sections if body]


def _extract_plain(path: str) -> List[Tuple[str, str]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # group paragraphs into ~MAX_CHUNK_WORDS blocks
    blocks, current, count = [], [], 0
    for p in paragraphs:
        n = len(p.split())
        if current and count + n > MAX_CHUNK_WORDS:
            blocks.append("\n\n".join(current))
            current, count = [], 0
        current.append(p)
        count += n
    if current:
        blocks.append("\n\n".join(current))
    return [(f"Part {i}", b) for i, b in enumerate(blocks, start=1)]


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".pptx": _extract_pptx,
    ".docx": _extract_docx,
    ".txt": _extract_plain,
    ".md": _extract_plain,
}


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def load_file_chunks(path: str) -> List[Dict[str, Any]]:
    """Extract and chunk one lecture file. Returns [] if nothing readable."""
    ext = os.path.splitext(path)[1].lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        return []

    source = os.path.basename(path)
    chunks: List[Dict[str, Any]] = []
    for location, raw_text in extractor(path):
        text = _clean(raw_text)
        if len(text.split()) < MIN_CHUNK_WORDS:
            continue
        windows = _split_long_text(text)
        for w_idx, window in enumerate(windows, start=1):
            loc = location if len(windows) == 1 else f"{location} (part {w_idx})"
            chunks.append({"source": source, "location": loc, "text": window})
    return chunks


def list_material_files(folder: str) -> List[str]:
    """All supported lecture files in `folder`, sorted by name."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.lower().endswith(SUPPORTED_EXTENSIONS) and not name.startswith(".")
    )


def load_materials(folder: str) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Load every lecture file in `folder`.

    Returns (chunks, errors) where each chunk gets a global integer `id`, and
    `errors` maps file name -> error message for files that could not be read
    (e.g. scanned PDFs with no text layer).
    """
    chunks: List[Dict[str, Any]] = []
    errors: Dict[str, str] = {}
    for path in list_material_files(folder):
        name = os.path.basename(path)
        try:
            file_chunks = load_file_chunks(path)
            if not file_chunks:
                errors[name] = "No extractable text (scanned PDF/images? needs OCR)."
            chunks.extend(file_chunks)
        except Exception as e:  # corrupted file, password-protected, etc.
            errors[name] = f"{type(e).__name__}: {e}"
    for i, chunk in enumerate(chunks):
        chunk["id"] = i
    return chunks, errors


def page_number(location: str) -> int:
    """'Page 12' / 'Page 12 (part 2)' -> 12   (0 when the location is not a PDF page)."""
    m = re.match(r"Page (\d+)", location or "")
    return int(m.group(1)) if m else 0


def render_pdf_page(path: str, page: int, scale: float = 1.6):
    """PNG bytes of one PDF page (to show the lecture slide in the UI), or None."""
    try:
        import io
        import pypdfium2 as pdfium

        image = pdfium.PdfDocument(path)[page - 1].render(scale=scale).to_pil()
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None
