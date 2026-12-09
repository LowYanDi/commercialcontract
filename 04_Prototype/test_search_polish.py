"""Regression checks against the original CUAD database; simulated semantic inference."""
import sqlite3
from pathlib import Path
import numpy as np
import pymupdf
from smart_search import search_contracts, words
from refined_search import run_search, TEXT
from search import ContractSearch
from document_viewer import verified_preview_pages, render_page
from highlighting import highlight_pdf
DB=Path(__file__).with_name('contracts.db'); ROOT=DB.parent.parent
q='Find a supply agreement between SutroVax and Sutro Biopharma in May 2018 under California law'
out=search_contracts(DB,q); r=out['results'][0]
assert r['document_id']=='CUAD_0464'
with sqlite3.connect(DB) as con:
    path=ROOT/con.execute('SELECT pdf_path FROM documents WHERE document_id=?',(r['document_id'],)).fetchone()[0]
    texts=dict(con.execute('SELECT page_number,text FROM pages WHERE document_id=?',(r['document_id'],)))
    rows=con.execute("SELECT label,text,page_number,start_char,end_char FROM entities WHERE document_id=? AND source='ner_model'",(r['document_id'],)).fetchall()
pairs=set(map(tuple,r['matched_pairs']))
ents=[dict(label=l,text=texts[p][a:b],page_number=p,start=a,end=b) for l,v,p,a,b in rows if (l,v) in pairs and p is not None]
annotated,n_ok,errors=highlight_pdf(str(path),ents,texts)
assert n_ok==5 and not errors
entity_words={w for _,v in pairs for w in words(v)}
keywords=tuple(t for t in r['matched_terms'] if t not in entity_words)[:6]
terms=tuple(dict.fromkeys((*keywords,*(v for _,v in sorted(pairs)),*(out['criteria'][i].query_text for i in r['criteria_matches']))))
verified,evidence=verified_preview_pages(annotated,terms,[1,29,30]); assert set(verified)=={1,29,30} and not evidence
with pymupdf.open(stream=annotated,filetype='pdf') as doc:
    image,hits=render_page(doc,30,terms); assert image and hits>0
print(f'PASS: CUAD_0464 pages 1, 29, 30; {hits} literal highlights on page 30',flush=True)
with pymupdf.open() as doc:
    doc.new_page().insert_text((72,72),'Unrelated evidence'); raw=doc.tobytes()
assert verified_preview_pages(raw,('California',),[1])==((),(1,))
print('PASS: evidence-only page distinguished from verified matches',flush=True)
strict=search_contracts(DB,'sponsorship agreement between A and B in California',require_all=True,limit='All')
assert strict['candidate_count']==len(strict['results'])==8
assert all(len(r['criteria_matches'])==len(strict['criteria']) for r in strict['results'])
print('PASS: all eight strict matches',flush=True)
q='California'; base=search_contracts(DB,q,limit='All')
ids=[r['document_id'] for r in base['results']]
assert len(set(ids))==len(ids)==base['candidate_count']>20
print(f'PASS: all {len(ids)} flexible candidates retained',flush=True)
def mock(texts):
    assert len(texts)==21
    return np.array([[1.,float(i+1)] for i in range(len(texts))])
ranked=search_contracts(DB,q,limit='All',embed_fn=mock)
assert ranked['semantic_used'] and ranked['semantic_shortlist_count']==20
assert set(r['document_id'] for r in ranked['results'][:20])==set(ids[:20])
assert [r['document_id'] for r in ranked['results'][20:]]==ids[20:]
assert all(r['semantic'] is None for r in ranked['results'][20:])
print('PASS: semantic reranking restricted to 20 candidates; full remainder preserved',flush=True)
engine=ContractSearch(DB,source='ner_model'); advanced=run_search(engine,TEXT,'limitation of liability',max_docs=None)
assert len(advanced['results'])==advanced['total']==145; engine.con.close()
print('PASS: all 145 Advanced Search full-text results',flush=True)
