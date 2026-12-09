"""Recent-document regression checks on a disposable copy of the CUAD database.
Run: python 04_Prototype/test_doculens.py [path/to/contracts.db]
Uses real PDF extraction and simulated NER predictions; no model downloads.
"""
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
import pymupdf
from ingest import ingest_pdf
from management import recent_documents, delete_uploaded, stats

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('contracts.db')


def pdf_bytes(text):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()


def fake_ner(document):
    entities = []
    for p in document['pages']:
        value = 'SUPPLY AGREEMENT'
        start = p['text'].find(value)
        if start >= 0:
            entities.append(dict(label='AGREEMENT_TYPE', text=value, page_number=p['page_number'],
                                 start=start, end=start+len(value), confidence=1.0))
    return {'entities': entities}


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    db = root / 'contracts.db'
    # Use SQLite backup to include committed WAL content if present.
    with sqlite3.connect(source) as src, sqlite3.connect(db) as dst:
        src.backup(dst)
    baseline = stats(db)
    existing_recent = recent_documents(db)
    assert all(row['document_id'].startswith('UPLOAD_') for row in existing_recent)
    if not baseline['uploaded']:
        assert not existing_recent
    print('PASS: recent documents exclude original dataset records; clean database shows empty state')
    ids = []
    for i in range(6):
        raw = pdf_bytes(f'SUPPLY AGREEMENT\nDoculens regression document {i} with distinct body text.')
        result = ingest_pdf(db, root, raw, f'doculens_test_{i}.pdf', extract_entities=fake_ner, use_ocr=False)
        assert result['status'] == 'added'
        ids.append(result['document_id'])
    recent = recent_documents(db)
    assert [r['document_id'] for r in recent] == ids[-5:][::-1]
    assert all(r['n_pages'] == 1 and r['n_entities'] == 1 and r['agreement_type'] == 'SUPPLY AGREEMENT' for r in recent)
    assert recent_documents(db, limit=1)[0]['document_id'] == ids[-1]
    print('PASS: newest first, five-document limit, metadata and predicted agreement type')
    # A missing NER prediction must not be replaced with a fabricated agreement type.
    newest = ingest_pdf(db, root, pdf_bytes('Doculens regression: text with no agreement title.'),
                        'no_entities.pdf', extract_entities=fake_ner, use_ocr=False)['document_id']
    row = recent_documents(db)[0]
    assert row['document_id'] == newest and row['n_entities'] == 0 and row['agreement_type'] is None
    print('PASS: documents with zero entities are represented accurately')
    assert not delete_uploaded(db, root, newest)
    assert not delete_uploaded(db, root, ids[-1])
    assert recent_documents(db)[0]['document_id'] == ids[-2]
    print('PASS: deletion removes records from recent documents and reveals previous upload')
    for docid in reversed(ids[:-1]):
        assert not delete_uploaded(db, root, docid)
    assert stats(db) == baseline
    assert recent_documents(db) == existing_recent
    with sqlite3.connect(db) as con:
        assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    print('PASS: original statistics and database integrity preserved')
print('ALL DOCULENS BACKEND CHECKS PASSED')
