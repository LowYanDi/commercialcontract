"""
ingest.py  (Member 3: Database, Semantic Search & Interface)

Adds a NEW contract PDF to the database (the "upload" pipeline of the system):

    PDF -> text extraction (document_processor.py, OCR fallback via ocr_processor.py)
        -> NER (ner.py)  -> SQLite (documents, pages, entities)  -> searchable and highlightable

The uploaded PDF is stored under <project folder>/uploads/. If OCR was needed, the searchable
working copy is stored too and used for highlighting, because the NER offsets refer to its text.

    from ingest import ingest_pdf
    result = ingest_pdf("contracts.db", ".", pdf_bytes, "contract.pdf")
"""
import hashlib
import re
import sqlite3
from pathlib import Path

from database import load_ner_entities


def _safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:60] or "contract"


def _next_document_id(con):
    row = con.execute("SELECT MAX(CAST(SUBSTR(document_id, 8) AS INTEGER)) FROM documents "
                      "WHERE document_id LIKE 'UPLOAD_%'").fetchone()
    return f"UPLOAD_{(row[0] or 0) + 1:04d}"


def _extract(document_id, pdf_path, ocr_path, use_ocr, say):
    """Direct text extraction; OCR fallback for pages without extractable text."""
    import document_processor
    say("Extracting text from the PDF...")
    document, _ = document_processor.process_document(document_id, pdf_path, split="uploaded")
    empty = [p["page_number"] for p in document["pages"] if not p["text"].strip()]
    document["processing_pdf_path"] = str(pdf_path)
    document["ocr_pages"] = []
    if empty and use_ocr:
        say(f"{len(empty)} page(s) have no extractable text. Running OCR (Tesseract)...")
        try:
            import ocr_processor
            document, _ = ocr_processor.process_document_with_ocr(document_id, pdf_path, ocr_output_path=ocr_path,
                                                                  split="uploaded")
        except Exception as exc:                         # keep going with the direct extraction
            say(f"OCR could not be run ({type(exc).__name__}: {exc}). Continuing without it.")
    return document


def ingest_pdf(db_path, root, pdf_bytes, filename, extract_entities=None, use_ocr=True, progress=None):
    """Process one PDF and store it. Returns a summary dict:
    {status: 'added' | 'duplicate', document_id, filename, n_pages, ocr_pages, entities, offset_mismatches, pdf_path}.
    extract_entities(document_record) -> {'entities': [...]} defaults to ner.extract_entities."""
    say = progress or (lambda msg: None)
    root = Path(root)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        document_id = _next_document_id(con)
        uploads = root / "uploads"
        uploads.mkdir(exist_ok=True)
        saved = uploads / f"{document_id}_{_safe_name(filename)}.pdf"
        saved.write_bytes(pdf_bytes)
        ocr_path = uploads / f"{document_id}_{_safe_name(filename)}_searchable.pdf"

        document = _extract(document_id, saved, ocr_path, use_ocr, say)
        pages = document["pages"]
        full_text = " ".join(" ".join(p["text"].split()) for p in pages)
        if not full_text.strip():
            saved.unlink(missing_ok=True)
            raise ValueError("No text could be extracted from this PDF (it may be a scan; enable OCR).")

        text_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        known = con.execute("SELECT document_id FROM documents WHERE text_hash = ?", (text_hash,)).fetchone()
        if known:
            saved.unlink(missing_ok=True)
            ocr_path.unlink(missing_ok=True)
            return {"status": "duplicate", "document_id": known[0], "filename": filename}

        say("Running named entity recognition (the first run loads the model and can take a few minutes)...")
        if extract_entities is None:
            import ner
            extract_entities = ner.extract_entities
        entities = extract_entities(document)["entities"]

        texts = {p["page_number"]: p["text"] for p in pages}
        bad = sum(1 for e in entities
                  if " ".join(texts.get(e["page_number"], "")[e["start"]:e["end"]].split()) != " ".join(e["text"].split()))

        say("Saving to the database...")
        ocr_pages = document.get("ocr_pages") or []
        stored_pdf = Path(document.get("processing_pdf_path", saved))
        pdf_rel = stored_pdf.resolve().relative_to(root.resolve()).as_posix()
        try:
            with con:
                con.execute(
                    "INSERT INTO documents(document_id, filename, pdf_path, txt_path, annotation_row, split, "
                    "character_count, text_hash, n_pages) VALUES (?,?,?,?,NULL,'uploaded',?,?,?)",
                    (document_id, filename, pdf_rel, "", sum(len(p["text"]) for p in pages), text_hash, len(pages)))
                con.executemany("INSERT INTO pages(document_id, page_number, text) VALUES (?,?,?)",
                                [(document_id, p["page_number"], p["text"]) for p in pages])
                load_ner_entities(con, [{"document_id": document_id, **e} for e in entities])
        except sqlite3.IntegrityError as exc:
            raise RuntimeError("The database was built with an older schema that does not accept uploads. "
                               "Rebuild contracts.db with the latest database.py.") from exc

        return {"status": "added", "document_id": document_id, "filename": filename, "n_pages": len(pages),
                "ocr_pages": ocr_pages, "entities": entities, "offset_mismatches": bad, "pdf_path": pdf_rel}
    finally:
        con.close()
