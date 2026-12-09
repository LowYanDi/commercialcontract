"""Document browsing, live statistics and protected removal of uploaded contracts."""
from contextlib import closing
from pathlib import Path
import sqlite3
from ingest import _safe_name


def stats(db_path):
    with closing(sqlite3.connect(db_path)) as con:
        total, uploaded, pages = con.execute(
            "SELECT COUNT(*), SUM(split='uploaded'), COALESCE(SUM(n_pages),0) FROM documents"
        ).fetchone()
        entities = con.execute("SELECT COUNT(*) FROM entities WHERE source='ner_model'").fetchone()[0]
        by_label = con.execute("SELECT label, COUNT(*) FROM entities WHERE source='ner_model' GROUP BY label ORDER BY label").fetchall()
        by_split = con.execute("SELECT split, COUNT(*) FROM documents GROUP BY split ORDER BY split").fetchall()
    return dict(total=total, uploaded=uploaded or 0, pages=pages, entities=entities, by_label=by_label, by_split=by_split)


def browse(db_path, scope='all', query=''):
    with closing(sqlite3.connect(db_path)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT document_id,filename,split,n_pages,pdf_path FROM documents ORDER BY document_id").fetchall()
    q = query.strip().casefold()
    return [dict(r) for r in rows if (scope == 'all' or (scope == 'existing' and r['split'] != 'uploaded') or r['split'] == scope)
            and (not q or q in (r['document_id']+' '+r['filename']).casefold())]


def recent_documents(db_path, limit=5):
    """Latest surviving uploads by numeric upload ID. No timestamp exists in this schema."""
    limit = max(1, min(int(limit), 50))
    with closing(sqlite3.connect(db_path)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT d.document_id, d.filename, d.n_pages, "
            "(SELECT COUNT(*) FROM entities e WHERE e.document_id=d.document_id "
            " AND e.source='ner_model') AS n_entities, "
            "(SELECT e.text FROM entities e WHERE e.document_id=d.document_id "
            " AND e.source='ner_model' AND e.label='AGREEMENT_TYPE' "
            " ORDER BY e.confidence DESC, e.entity_id LIMIT 1) AS agreement_type "
            "FROM documents d WHERE d.split='uploaded' "
            "ORDER BY CAST(SUBSTR(d.document_id,8) AS INTEGER) DESC, d.document_id DESC LIMIT ?",
            (limit,)).fetchall()
    return [dict(row) for row in rows]


def original_path(root, info):
    if info['split'] == 'uploaded':
        p = Path(root) / 'uploads' / f"{info['document_id']}_{_safe_name(info['filename'])}.pdf"
        return p
    return Path(root) / info['pdf_path']


def delete_uploaded(db_path, root, document_id):
    """Remove an uploaded record, cascading to its pages/entities; remove its own files.
    Does not accept dataset records or paths outside the uploads directory.
    Returns file-cleanup warnings (if any). Intended for supervised prototype use.
    """
    uploads = (Path(root) / 'uploads').resolve()
    with closing(sqlite3.connect(db_path, timeout=15)) as con:
        con.row_factory = sqlite3.Row
        con.execute('PRAGMA foreign_keys=ON')
        with con:
            con.execute('BEGIN IMMEDIATE')
            row = con.execute("SELECT * FROM documents WHERE document_id=? AND split='uploaded'", (document_id,)).fetchone()
            if row is None or not document_id.startswith('UPLOAD_'):
                raise ValueError('Only existing uploaded contracts can be deleted.')
            original = original_path(root, row)
            searchable = original.with_name(original.stem + '_searchable.pdf')
            stored = Path(root) / row['pdf_path']
            paths = {original, searchable, stored}
            # Refuse inconsistent paths rather than risk removing a dataset PDF.
            for p in paths:
                if p.resolve().parent != uploads or not p.name.startswith(document_id+'_') or p.is_symlink():
                    raise ValueError('Unexpected upload file path; deletion refused.')
            # Check the recorded files are not shared by another document.
            for other in con.execute('SELECT pdf_path FROM documents WHERE document_id<>?', (document_id,)):
                if (Path(root)/other[0]).resolve() in {p.resolve() for p in paths}:
                    raise ValueError('Another contract refers to this file; deletion refused.')
            con.execute("DELETE FROM documents WHERE document_id=? AND split='uploaded'", (document_id,))
        warnings = []
        for p in paths:
            try:
                p.unlink(missing_ok=True)
            except OSError as exc:
                warnings.append(f'{p.name}: {exc}')
    return warnings
