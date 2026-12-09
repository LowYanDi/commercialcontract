"""Smart Search smoke checks; not an independent retrieval evaluation.
Run python test_smart_search.py [contracts.db] [--semantic].
Default tests use real CUAD records and simulated inference for semantic flow.
"""
import sqlite3, tempfile, sys
from pathlib import Path
import numpy as np
import pymupdf
from ingest import ingest_pdf
from management import delete_uploaded
from smart_search import search_contracts
args=[a for a in sys.argv[1:] if a!='--semantic']
DB=Path(args[0]) if args else Path(__file__).with_name('contracts.db')
CASES=[
('Find a supply agreement between SutroVax and Sutro Biopharma signed in May 2018 involving vaccine manufacturing and governed by California law.','CUAD_0464',5),
('Find an event sponsorship agreement between Newegg and Allied Esports International signed on February 1, 2019, governed by California.','CUAD_0019',5),
('Find a sponsorship contract between Jacksonville Jaguars and ARC Group signed on 27 November 2017.','CUAD_0028',4),
('Find a co-branding and advertising agreement between I-Escrow and 2themart.com dated June 21 1999 under California law.','CUAD_0001',5),
('NFL football stadium sponsorship and advertising rights for a restaurant chain','CUAD_0028',0),
('technology e-commerce sponsorship for an esports arena with computer systems and gaming products','CUAD_0019',0),
('vaccine manufacturing using cell-free expression of proteins and custom reagents','CUAD_0464',0)]
for query,target,n in CASES:
    out=search_contracts(DB,query); top=out['results'][0]
    assert top['document_id']==target and len(out['criteria'])==len(top['criteria_matches'])==n
    assert top['evidence'] and not out['semantic_used']
    with sqlite3.connect(DB) as con:
        for p,text in top['evidence']:
            page=con.execute('SELECT text FROM pages WHERE document_id=? AND page_number=?',(target,p)).fetchone()[0]
            assert text in ' '.join(page.split())
    if target=='CUAD_0464' and n: assert {1,29}<=set(top['match_pages'])
    print(f'PASS: {target} rank 1, {n} recognised criteria, source passages verified',flush=True)
wrong='Find a sponsorship agreement between Newegg and Allied Esports International signed in 2099'
loose=search_contracts(DB,wrong)
assert loose['results'][0]['document_id']=='CUAD_0019' and len(loose['results'][0]['criteria_matches'])<len(loose['criteria'])
assert not search_contracts(DB,wrong,require_all=True)['results']
for q in ['zznonexistent123','find a contract','']: assert not search_contracts(DB,q)['results']
print('PASS: partial, strict mismatch, empty and unrelated queries',flush=True)
scoped=search_contracts(DB,CASES[0][0],split='development',require_all=True)
assert scoped['results'][0]['document_id']=='CUAD_0464' and all(x['split']=='development' for x in scoped['results'])
assert not search_contracts(DB,CASES[0][0],split='evaluation',require_all=True)['results']
print('PASS: scope and strict criteria',flush=True)
def embed(texts):
    assert 2<=len(texts)<=21
    return np.array([[1,.1] if 'vaccine' in t.lower() else [.1,1] for t in texts],dtype=np.float32)
mock=search_contracts(DB,CASES[0][0],embed_fn=embed)
assert mock['semantic_used'] and mock['results'][0]['document_id']=='CUAD_0464'
assert all(r['semantic'] is not None for r in mock['results'])
def failing(_): raise RuntimeError('simulated model unavailable')
fallback=search_contracts(DB,CASES[0][0],embed_fn=failing)
assert not fallback['semantic_used'] and fallback['semantic_error']=='RuntimeError' and fallback['results'][0]['document_id']=='CUAD_0464'
print('PASS: bounded semantic reranking and fallback (simulated)',flush=True)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);db=root/'contracts.db'
    with sqlite3.connect(DB) as src,sqlite3.connect(db) as dst: src.backup(dst)
    with pymupdf.open() as pdf:
        p=pdf.new_page();p.insert_text((72,72),'SUPPLY AGREEMENT\nDoculens Astralwing Test LLC\nUnique ultramarine widget shipment');raw=pdf.tobytes()
    def mock_ner(doc):
        text=doc['pages'][0]['text'];v='Doculens Astralwing Test LLC';start=text.index(v)
        return {'entities':[dict(label='CONTRACT_PARTY',text=v,page_number=1,start=start,end=start+len(v),confidence=1.0)]}
    did=ingest_pdf(db,root,raw,'smart_test.pdf',extract_entities=mock_ner,use_ocr=False)['document_id']
    q='Find Doculens Astralwing Test with ultramarine widget shipment'
    assert search_contracts(db,q,split='uploaded')['results'][0]['document_id']==did
    assert not delete_uploaded(db,root,did)
    assert all(x['document_id']!=did for x in search_contracts(db,q,split='uploaded')['results'])
    with sqlite3.connect(db) as con: assert con.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
print('PASS: upload and deletion reflected in fresh search; integrity preserved',flush=True)
if '--semantic' in sys.argv:
    from search import ContractSearch
    engine=ContractSearch(DB,source='ner_model')
    for query,target,_ in CASES:
        out=search_contracts(DB,query,embed_fn=engine._embed)
        assert out['semantic_used'],out['semantic_error']
        rank=next((i for i,d in enumerate(out['results'],1) if d['document_id']==target),None)
        print(f'LIVE MINILM: {target} rank {rank or "outside top 5"}',flush=True)
    engine.con.close()
print('ALL SMART SEARCH SMOKE CHECKS PASSED',flush=True)
