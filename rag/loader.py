"""
Reads text out of uploaded files.
Right now it supports PDF, TXT and DOCX.

Each file gives back a list of "pages". For a PDF one page = one real page.
TXT and DOCX don't really have pages, so I keep the whole thing as page 1.
I keep the page number because later we show it in the source citation.
"""

import io
import re

from pypdf import PdfReader
from docx import Document


def clean_text(text):
    # PDFs give a lot of broken lines and extra spaces, so fix them a bit
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # join words broken with hyphen
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_pdf(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # PDF breaks lines in the middle of sentences. Join a line with the
        # next one if it doesn't end with a full stop / colon etc.
        text = re.sub(r"(?<![.:!?])\n(?!\n)", " ", text)
        pages.append((i + 1, clean_text(text)))
    return pages


def read_txt(file_bytes):
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")
    return [(1, clean_text(text))]


def read_docx(file_bytes):
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]

    # tables are not inside doc.paragraphs, so read them separately
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            parts.append(" | ".join(cells))

    return [(1, clean_text("\n".join(parts)))]


def load_file(file_name, file_bytes):
    """Returns a list of dicts: {"text", "source", "page"}"""
    ext = file_name.lower().rsplit(".", 1)[-1]

    if ext == "pdf":
        pages = read_pdf(file_bytes)
    elif ext == "txt":
        pages = read_txt(file_bytes)
    elif ext == "docx":
        pages = read_docx(file_bytes)
    else:
        raise ValueError(f"File type .{ext} is not supported. Use PDF, TXT or DOCX.")

    result = []
    for page_no, text in pages:
        if text:  # skip empty pages (scanned PDFs have no text)
            result.append({"text": text, "source": file_name, "page": page_no})
    return result
