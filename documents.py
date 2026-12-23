"""Turning files into short passages that can be searched and cited."""
import json
import re
from pathlib import Path

SITE_PAGES = Path(__file__).parent / "data" / "nayepankh.json"
# The embedding model reads about 256 word pieces and ignores the rest, so a
# longer passage would have text that no search by meaning could find.
MAX_CHARS = 800


def split_long(text, limit=MAX_CHARS):
    """
    Split at sentence ends. Each piece repeats the last sentence of the one
    before it, so a fact that runs across the cut is whole in one of them.
    """
    if len(text) <= limit:
        return [text]
    pieces, current = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        # A "sentence" can be a whole table in a PDF. Cut it to size.
        for part in (sentence[i:i + limit] for i in range(0, len(sentence), limit)):
            if current and len(" ".join([*current, part])) > limit:
                pieces.append(" ".join(current))
                overlap = current[-1]
                current = [overlap] if len(overlap) + len(part) < limit else []
            current.append(part)
    if current:
        pieces.append(" ".join(current))
    return pieces


def load_website(path=SITE_PAGES):
    """NayePankh's website, as saved by website.py. Returns the passages and the date they were read."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    passages = [{**p, "text": piece, "page": None} for p in saved["passages"] for piece in split_long(p["text"])]
    return passages, saved["fetched"]


def load_upload(name, file):
    """Passages from an uploaded PDF or text file."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        pages = [(n, page.extract_text() or "") for n, page in enumerate(PdfReader(file).pages, start=1)]
    else:
        pages = [(None, file.read().decode("utf-8", errors="replace"))]

    passages = []
    for number, text in pages:
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = " ".join(paragraph.split())  # PDFs break lines mid-sentence
            if len(paragraph) < 20:  # page numbers and stray headings
                continue
            for piece in split_long(paragraph):
                passages.append({"title": Path(name).stem, "text": piece, "source": name, "page": number})
    return passages
