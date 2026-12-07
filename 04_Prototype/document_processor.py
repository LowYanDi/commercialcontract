"""Commercial contract document processing module."""

import pymupdf
import re
from pathlib import Path

CHUNK_SIZE = 120
CHUNK_OVERLAP = 30

def extract_pdf(document_id, pdf_path):

    pages = []

    with pymupdf.open(pdf_path) as doc:

        for page_number, page in enumerate(doc, start=1):

            text = page.get_text("text")

            pages.append({
                "page_number": page_number,
                "text": text,
                "character_count": len(text)
            })

    return {
        "document_id": document_id,
        "filename": pdf_path.name,
        "page_count": len(pages),
        "total_characters": sum(
            p["character_count"] for p in pages
        ),
        "pages": pages
    }


def chunk_page(
    document_id,
    page_number,
    text,
    split,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunking parameters")

    if not text.strip():
        return []

    words = list(re.finditer(r"\S+", text))

    chunks = []
    word_start = 0
    chunk_number = 1

    while word_start < len(words):

        word_end = min(
            word_start + chunk_size,
            len(words)
        )

        start_char = words[word_start].start()
        end_char = words[word_end - 1].end()

        chunk_text = text[start_char:end_char]

        chunks.append({
            "chunk_id": (
                f"{document_id}_"
                f"P{page_number:04d}_"
                f"C{chunk_number:04d}"
            ),
            "document_id": document_id,
            "page_number": page_number,
            "chunk_number": chunk_number,
            "text": chunk_text,
            "start_char": start_char,
            "end_char": end_char,
            "word_count": word_end - word_start,
            "character_count": len(chunk_text),
            "split": split
        })

        if word_end == len(words):
            break

        word_start = word_end - overlap
        chunk_number += 1

    return chunks


def process_document(
    document_id,
    pdf_path,
    split="uploaded",
    chunk_size=120,
    overlap=30
):

    pdf_path = Path(pdf_path)

    document = extract_pdf(
        document_id,
        pdf_path
    )

    document["split"] = split

    chunks = []

    for page in document["pages"]:

        chunks.extend(
            chunk_page(
                document_id=document_id,
                page_number=page["page_number"],
                text=page["text"],
                split=split,
                chunk_size=chunk_size,
                overlap=overlap
            )
        )

    return document, chunks


