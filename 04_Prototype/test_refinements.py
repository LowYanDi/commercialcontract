"""Backend regression checks using a disposable copy of the original CUAD database.
Run: python test_refinements.py [contracts.db]
Real PDF extraction; test doubles for NER and embedding inference.
"""
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
from ingest import ingest_pdf
from management import browse, delete_uploaded, stats
from refined_search import ALL, TEXT, run_search
from search import ContractSearch

source_db = Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('contracts.db'))

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    db=root/'contracts.db'
    shutil.copyfile(source_db,db)
    before=stats(db)
    engine=ContractSearch(db,source='ner_model')
    exact=run_search(engine,'AGREEMENT_TYPE','supply agreement',max_docs=5,use_semantic=False)
    assert exact['mode']=='EXACT' and exact['total']>=23 and len(exact['results'])==5
    assert run_search(engine,ALL,'2themart.com',use_semantic=False)['results'][0]['document_id']=='CUAD_0001'
    assert run_search(engine,TEXT,'limitation of liability')['total']>=145
    filtered=run_search(engine,'AGREEMENT_TYPE','supply agreement',filters=[('JURISDICTION','California')],use_semantic=False)
    assert any(r['document_id']=='CUAD_0464' for r in filtered['results'])
    print('PASS: typed, all-entity, full-text and filtered retrieval')
    assert len(browse(db,'existing'))==509
    try:
        delete_uploaded(db,root,'CUAD_0001')
    except ValueError:
        pass
    else:
        raise AssertionError('Original CUAD document was not protected')
    print('PASS: CUAD browsing and deletion protection')
    values=[('AGREEMENT_TYPE','SUPPLY AGREEMENT'),('CONTRACT_PARTY','Refinement Test Company LLC'),('CONTRACT_PARTY','Refinement Test Buyer Inc.')]
    with pymupdf.open() as pdf:
        page=pdf.new_page()
        page.insert_text((72,72),'\n'.join(v for _,v in values)+'\nA synthetic document for regression testing only.')
        raw=pdf.tobytes()
    def fake_ner(document):
        ents=[]
        for page in document['pages']:
            for label,value in values:
                start=page['text'].find(value)
                if start>=0:
                    ents.append(dict(label=label,text=value,page_number=page['page_number'],start=start,end=start+len(value),confidence=1.0))
        return {'entities':ents}
    result=ingest_pdf(db,root,raw,'refinement_test.pdf',extract_entities=fake_ner,use_ocr=False)
    assert result['status']=='added' and len(result['entities'])==3
    docid=result['document_id']
    assert stats(db)['total']==before['total']+1
    assert stats(db)['uploaded']==before['uploaded']+1
    assert any(r['document_id']==docid for r in browse(db,'uploaded'))
    assert run_search(engine,ALL,'Refinement Test Company LLC',split='uploaded',use_semantic=False)['total']==1
    assert run_search(engine,TEXT,'Refinement Test Company LLC',split='uploaded')['total']==1
    assert ingest_pdf(db,root,raw,'refinement_test.pdf',extract_entities=fake_ner,use_ocr=False)['status']=='duplicate'
    print('PASS: upload (mock NER), live counts, uploaded retrieval and duplicate prevention')
    saved=root/result['pdf_path']
    searchable=saved.with_name(saved.stem+'_searchable.pdf')
    shutil.copyfile(saved,searchable)
    with sqlite3.connect(db) as con:
        con.execute('UPDATE documents SET pdf_path=? WHERE document_id=?',(searchable.relative_to(root).as_posix(),docid))
    assert not delete_uploaded(db,root,docid)
    assert not saved.exists() and not searchable.exists()
    with sqlite3.connect(db) as con:
        for table in ('documents','pages','entities'):
            assert con.execute(f'SELECT COUNT(*) FROM {table} WHERE document_id=?',(docid,)).fetchone()[0]==0
        assert con.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    assert stats(db)==before
    print('PASS: cascading deletion, both PDF copies removed, restored counts and integrity')
    # Synthetic vectors test the semantic control flow, not retrieval quality.
    def embed(texts):
        return np.array([[1,0] if ('supply' in t.lower() or 'goods procurement' in t.lower()) else [0,1] for t in texts],dtype='float32')
    semantic=ContractSearch(db,source='ner_model',embed_fn=embed)
    for mode in ('AGREEMENT_TYPE',ALL):
        out=run_search(semantic,mode,'goods procurement',max_docs=5)
        assert out['mode']=='SIMILAR' and out['results']
    print('PASS: typed and cross-category semantic fallback control flow (mock embeddings)')
    engine.con.close()
    semantic.con.close()
print('ALL BACKEND REGRESSION CHECKS PASSED')
