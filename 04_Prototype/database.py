"""
database.py  (Member 3: Database, Semantic Search & Interface)

Creates the SQLite database and fills it from the shared dataset files:

    01_Dataset/processed/dataset_manifest.csv   -> documents table (IDs, paths, split)
    01_Dataset/processed/pdf_audit.csv          -> page counts
    01_Dataset/raw/CUAD_v1/master_clauses.csv   -> TEMPORARY entities, found through the
                                                   manifest's annotation_row (0-based row)

Temporary entities are CUAD's human reference answers (source = 'cuad_reference').
When ner.py is ready, its predictions are inserted with source = 'ner_model'.
Reference annotations and model predictions are never mixed (assignment rule).

Splits: 407 development / 102 evaluation. Tune thresholds, synonyms and rules on
'development' only. Use 'evaluation' once, for the final retrieval results.

CLI:
    python database.py --root "<project folder>" --out contracts.db \
        --ner "<project folder>/01_Dataset/processed/extracted_entities.jsonl" \
        --pages "<project folder>/01_Dataset/processed/documents.jsonl"
"""
import argparse
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    document_id     TEXT PRIMARY KEY,                 -- standardized ID from the manifest, e.g. CUAD_0001 (UPLOAD_0001 for uploads)
    filename        TEXT NOT NULL,
    pdf_path        TEXT NOT NULL,                    -- relative to the project folder
    txt_path        TEXT NOT NULL,
    annotation_row  INTEGER,                          -- 0-based row in master_clauses.csv
    split           TEXT NOT NULL CHECK (split IN ('development', 'evaluation', 'uploaded')),
    character_count INTEGER,
    text_hash       TEXT,
    n_pages         INTEGER
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id     TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    label           TEXT NOT NULL,                    -- AGREEMENT_TYPE, CONTRACT_PARTY, AGREEMENT_DATE, JURISDICTION, ...
    text            TEXT NOT NULL,                    -- shown to the user
    normalized_text TEXT NOT NULL,                    -- lowercase / ISO date, used for exact matching
    page_number     INTEGER,                          -- filled by NER / highlighting later
    start_char      INTEGER,                          -- offsets in the extracted page text
    end_char        INTEGER,
    confidence      REAL,                             -- model confidence (NER only)
    source          TEXT NOT NULL CHECK (source IN ('cuad_reference', 'ner_model'))
);

CREATE TABLE IF NOT EXISTS pages (                    -- extracted page text; NER offsets refer to this text
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (document_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_entities_label_norm ON entities(label, normalized_text);
CREATE INDEX IF NOT EXISTS idx_entities_doc        ON entities(document_id);
CREATE INDEX IF NOT EXISTS idx_documents_split     ON documents(split);
"""

COLUMN_TO_LABEL = {
    "Document Name-Answer": "AGREEMENT_TYPE",
    "Parties-Answer": "CONTRACT_PARTY",
    "Agreement Date-Answer": "AGREEMENT_DATE",
    "Governing Law-Answer": "JURISDICTION",
    "Effective Date-Answer": "EFFECTIVE_DATE",
    "Expiration Date-Answer": "EXPIRATION_DATE",
    "Renewal Term-Answer": "RENEWAL_TERM",
}
DATE_LABELS = {"AGREEMENT_DATE", "EFFECTIVE_DATE", "EXPIRATION_DATE"}


# ----------------------------------------------------------------- cleaning helpers
def clean(s):
    s = str(s).replace("\xa0", " ").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip(" \t\n\"'")


def to_iso(s):
    """'5/8/14' -> '2014-05-08'; None if it is not a plain date."""
    for fmt in ("%m/%d/%y", "%m/%d/%Y", "%d/%m/%Y"):   # last one is only a rare fallback
        try:
            return datetime.strptime(s.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def is_placeholder(text):
    """CUAD redacts some values: '[*]', '[ * * * ]', '02/[]/2017'. Useless for search."""
    return "[" in text or not re.search(r"[A-Za-z0-9]", text)


def split_values(label, raw):
    raw = clean(raw)
    if not raw or raw.lower() in {"nan", "[]"}:
        return []
    if label == "CONTRACT_PARTY":
        parties = []
        for p in raw.split(";"):
            p = re.sub(r"\s*\(.*$", "", clean(p)).strip()      # drop ("Licensor") style definitions
            if p:
                parties.append(p)
        return parties
    if label == "AGREEMENT_TYPE":
        return [raw]
    return [v.strip() for v in raw.split(";") if v.strip()]


def normalize(label, text):
    if label in DATE_LABELS:
        iso = to_iso(text)
        if iso:
            return iso
    return clean(text).lower()


# ----------------------------------------------------------------- loaders
def create_schema(con):
    con.executescript(SCHEMA)


def load_manifest(con, root):
    """Import document metadata from dataset_manifest.csv (+ page counts from pdf_audit.csv)."""
    proc = Path(root) / "01_Dataset" / "processed"
    manifest = pd.read_csv(proc / "dataset_manifest.csv")
    audit = pd.read_csv(proc / "pdf_audit.csv").drop_duplicates("filename").set_index("filename")
    pages = manifest["filename"].map(audit["pages"])

    rows = [(r.document_id, r.filename, r.pdf_path, r.txt_path, int(r.annotation_row), r.split,
             int(r.character_count), r.text_hash, None if pd.isna(p) else int(p))
            for r, p in zip(manifest.itertuples(), pages)]
    con.executemany(
        "INSERT INTO documents(document_id, filename, pdf_path, txt_path, annotation_row, split, "
        "character_count, text_hash, n_pages) VALUES (?,?,?,?,?,?,?,?,?)", rows)
    return manifest


def load_reference_entities(con, root, manifest):
    """TEMPORARY entities from CUAD reference answers, located via the manifest's annotation_row."""
    master = pd.read_csv(Path(root) / "01_Dataset" / "raw" / "CUAD_v1" / "master_clauses.csv")
    n = 0
    for r in manifest.itertuples():
        row = master.iloc[int(r.annotation_row)]
        seen = set()
        for col, label in COLUMN_TO_LABEL.items():
            if col not in master.columns or pd.isna(row[col]):
                continue
            for v in split_values(label, row[col]):
                if is_placeholder(v):
                    continue
                norm = normalize(label, v)
                if (label, norm) in seen:
                    continue
                seen.add((label, norm))
                con.execute(
                    "INSERT INTO entities(document_id,label,text,normalized_text,source) "
                    "VALUES (?,?,?,?,'cuad_reference')", (r.document_id, label, v, norm))
                n += 1
    return n


def _ner_normalized(label, text, given):
    """Use Member 2's ISO date when it is one; otherwise our own normalisation (same as reference)."""
    if label in DATE_LABELS and given and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(given)):
        return given
    return normalize(label, text)


def load_ner_entities(con, entities):
    """Insert Member 2's predictions (source = 'ner_model').
    Each item: {document_id, label, text, [normalized_text], page_number, start, end, [confidence]}."""
    n = 0
    for e in entities:
        text = clean(e["text"])
        if not re.search(r"[A-Za-z0-9]", text):
            continue
        con.execute(
            "INSERT INTO entities(document_id,label,text,normalized_text,page_number,start_char,end_char,"
            "confidence,source) VALUES (?,?,?,?,?,?,?,?,'ner_model')",
            (e["document_id"], e["label"], text,
             _ner_normalized(e["label"], text, e.get("normalized_text")),
             e.get("page_number"), e.get("start"), e.get("end"), e.get("confidence")))
        n += 1
    return n


def load_ner_jsonl(con, path):
    """Load extracted_entities.jsonl (one JSON record per document). Returns (inserted, skipped_docs)."""
    import json
    known = {r[0] for r in con.execute("SELECT document_id FROM documents")}
    batch, skipped = [], 0
    with open(path, encoding="utf8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["document_id"] not in known:
                skipped += 1
                continue
            batch.extend({"document_id": rec["document_id"], **e} for e in rec["entities"])
    return load_ner_entities(con, batch), skipped


def load_pages(con, path):
    """Load documents.jsonl (Member 1): per-page text, the reference for NER offsets and highlighting."""
    import json
    known = {r[0] for r in con.execute("SELECT document_id FROM documents")}
    n = 0
    with open(path, encoding="utf8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["document_id"] not in known:
                continue
            con.executemany("INSERT INTO pages(document_id, page_number, text) VALUES (?,?,?)",
                            [(rec["document_id"], p["page_number"], p["text"]) for p in rec["pages"]])
            n += len(rec["pages"])
    return n


def build(root, out, ner_path=None, pages_path=None):
    out = Path(out)
    if out.exists():
        out.unlink()
    con = sqlite3.connect(out)
    create_schema(con)
    manifest = load_manifest(con, root)
    n_ents = load_reference_entities(con, root, manifest)
    if ner_path:
        n_ner, skipped = load_ner_jsonl(con, ner_path)
        print(f"NER predictions loaded: {n_ner} entities ({skipped} unknown documents skipped)")
    if pages_path:
        print(f"Page texts loaded: {load_pages(con, pages_path)} pages")
    con.commit()
    return con, len(manifest), n_ents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Shared project folder (contains 01_Dataset/)")
    ap.add_argument("--out", default="contracts.db")
    ap.add_argument("--ner", default=None,
                    help="path to extracted_entities.jsonl (Member 2); omit to load reference entities only")
    ap.add_argument("--pages", default=None,
                    help="path to documents.jsonl (page text, needed for offset-based PDF highlighting)")
    a = ap.parse_args()

    con, n_docs, n_ents = build(a.root, a.out, a.ner, a.pages)
    print(f"documents: {n_docs}   reference entities: {n_ents}")
    for split, n in con.execute("SELECT split, COUNT(*) FROM documents GROUP BY split"):
        print(f"  split {split:12s} {n} documents")
    for source, label, n, docs in con.execute(
            "SELECT source, label, COUNT(*), COUNT(DISTINCT document_id) FROM entities "
            "GROUP BY source, label ORDER BY source, 3 DESC"):
        print(f"  {source:14s} {label:16s} {n:5d} entities in {docs:3d} documents")
    con.close()


if __name__ == "__main__":
    main()
