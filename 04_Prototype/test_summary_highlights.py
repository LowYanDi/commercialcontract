"""Read-only tests: python test_summary_highlights.py [--ocr /path/to/scanned.pdf]."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import pymupdf
from contract_insights import document_summary, summarize_pages
from document_viewer import annotate_summary, render_page, SUMMARY_COLOR, verified_preview_pages
from highlighting import highlight_pdf

HERE = Path(__file__).resolve().parent


def is_blue(a):
    return a.type[0] == pymupdf.PDF_ANNOT_HIGHLIGHT and all(abs(x-y)<1e-5 for x,y in zip(a.colors['stroke'], SUMMARY_COLOR))


def test_contracts():
    db = HERE / 'contracts.db'
    with sqlite3.connect(db) as con:
        for did in ('CUAD_0464','CUAD_0019','CUAD_0001','CUAD_0028'):
            path, h = con.execute('SELECT pdf_path,text_hash FROM documents WHERE document_id=?',(did,)).fetchone()
            pdf = HERE.parent / path
            before_hash=sha256(pdf.read_bytes()).hexdigest()
            summary=document_summary(db,did,h)
            summary['page_texts']=dict(con.execute('SELECT page_number,text FROM pages WHERE document_id=?',(did,)))
            with pymupdf.open(pdf) as doc:
                counts, failures=annotate_summary(doc,summary)
                assert not failures, failures
                assert sum(counts.values())==len(summary['sentences'])==5
                assert set(counts)=={s['page'] for s in summary['sentences']}
                for page,count in counts.items():
                    assert sum(is_blue(a) for a in doc[page-1].annots())==count
                    assert render_page(doc,page)[0].startswith(b'\x89PNG')
            assert sha256(pdf.read_bytes()).hexdigest()==before_hash
            with pymupdf.open(pdf) as doc:
                assert not annotate_summary(doc,None)[0]
                for page in counts:
                    assert not any(is_blue(a) for a in (doc[page-1].annots() or ()))
            print(f'PASS {did}: five exact summary spans, source pages {sorted(counts)}, unchanged source file',flush=True)


def test_overlay():
    with pymupdf.open() as doc:
        page=doc.new_page()
        sentence='The supplier shall deliver the products to the customer within thirty business days.'
        page.insert_text((50,80),sentence[:47]+'\n'+sentence[47:],fontsize=11)
        page.insert_text((50,140),sentence[:47]+'\n'+sentence[47:],fontsize=11)
        doc.new_page().insert_text((50,80),'Other page')
        original=doc.tobytes()
    with pymupdf.open(stream=original,filetype='pdf') as doc:
        page=doc[0]; text=page.get_text('text'); start=text.index('The supplier',10); end=text.rindex('.')+1
        selected=dict(page=1,start=start,end=end,text=text[start:end])
        # Existing yellow annotation overlaps the second sentence, not the first.
        rects=page.search_for('supplier'); yellow=page.add_highlight_annot(rects[1]); yellow.update()
        annotated=doc.tobytes()
    with pymupdf.open(stream=annotated,filetype='pdf') as doc:
        summary=dict(sentences=[selected],page_texts={1:text})
        assert annotate_summary(doc,summary)==({1:1},[])
        page=doc[0]; annots=list(page.annots()); blues=[a for a in annots if is_blue(a)]
        assert len(annots)==2 and len(blues)==1
        assert blues[0].rect.y0>120 and len(blues[0].vertices)>=8 # exact second occurrence and multi-line span
        assert any(not is_blue(a) for a in annots)
        assert render_page(doc,1,('customer',))[1]==2
        assert not list(doc[1].annots() or ())
    with pymupdf.open(stream=original,filetype='pdf') as doc:
        bad=dict(sentences=[dict(selected,start=0),dict(selected,page=9)],page_texts={1:text})
        counts, failures=annotate_summary(doc,bad)
        assert not counts and len(failures)==2
        assert not list(doc[0].annots() or ())
        counts, failures=annotate_summary(doc,dict(sentences=[selected],page_texts={1:'wrong text'}))
        assert not counts and len(failures)==1
    print('PASS exact repeated occurrence, multiline coordinates, existing yellow annotation, mismatch and invalid page handling',flush=True)


def test_ocr(path):
    from ocr_processor import prepare_searchable_pdf
    with TemporaryDirectory() as tmp:
        p, pages=prepare_searchable_pdf(path, Path(tmp)/'searchable.pdf')
        assert pages, 'Input must be image-only'
        with pymupdf.open(p) as doc:
            texts={i:page.get_text('text') for i,page in enumerate(doc,1)}
            summary=summarize_pages(list(texts.items())); summary['page_texts']=texts
            assert summary['sentences'], 'No eligible complete sentences'
            counts, failures=annotate_summary(doc,summary)
            assert not failures, failures
            assert sum(counts.values())==len(summary['sentences'])
            assert all(render_page(doc,n)[0].startswith(b'\x89PNG') for n in counts)
            print(f'PASS OCR searchable copy: {sum(counts.values())} summary spans on {sorted(counts)}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--ocr',type=Path); args=parser.parse_args()
    test_contracts(); test_overlay()
    if args.ocr: test_ocr(args.ocr)
