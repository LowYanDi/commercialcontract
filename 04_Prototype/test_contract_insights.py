"""Run python test_contract_insights.py [path/to/contracts.db]. Read-only tests."""
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
from contract_insights import document_summary, summarize_pages, relevance_breakdown, MAX_CANDIDATES
from smart_search import Criterion, search_contracts

DB = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('contracts.db')
with sqlite3.connect(DB) as con:
    for did in ('CUAD_0464','CUAD_0019','CUAD_0001','CUAD_0028'):
        h=con.execute('SELECT text_hash FROM documents WHERE document_id=?',(did,)).fetchone()[0]
        pages=dict(con.execute('SELECT page_number,text FROM pages WHERE document_id=?',(did,)))
        result=document_summary(DB,did,h)
        assert 1<=len(result['sentences'])<=5
        assert result['ranked_count']<=MAX_CANDIDATES
        assert result==document_summary(DB,did,h)
        for s in result['sentences']:
            assert s['text']==pages[s['page']][s['start']:s['end']]
        print(f'PASS: {did}, {len(result["sentences"])} verbatim source spans, pages {[s["page"] for s in result["sentences"]]} ({result["ranked_count"]} ranked)',flush=True)
    try:
        document_summary(DB,'CUAD_0464','invalid-hash')
    except ValueError:
        pass
    else:
        raise AssertionError('Changed identity not rejected')
assert summarize_pages([(1,'')])['sentences']==[]
assert summarize_pages([(1,'CONFIDENTIAL\n123')])['sentences']==[]
one='The supplier shall deliver the ordered products to the customer within thirty days.'
assert summarize_pages([(1,one)])['sentences'][0]['text']==one
long=[(i,f'The supplier shall deliver the ordered products to the customer within {i} business days.') for i in range(1,401)]
assert summarize_pages(long)['ranked_count']==MAX_CANDIDATES
print('PASS: empty, one-sentence, long-document and changed-identity cases',flush=True)
criteria=[Criterion('AGREEMENT_TYPE','supply agreement','supply agreement'), Criterion('CONTRACT_PARTY','sutro','Sutro')]
for crit, sem in ((criteria,None),(criteria,.8),([],None),([],.8)):
    result=dict(entity_coverage=1/3 if crit else 0,lexical=.7,semantic=sem,criteria_matches={0:[{}]} if crit else {})
    expected=(.65/3+.20*.7+.15*.8 if sem is not None else .70/3+.30*.7) if crit else (.7*.7+.3*.8 if sem is not None else .7)
    d=relevance_breakdown(result,crit)
    assert math.isclose(d['total'],expected)
    assert math.isclose(sum(p['weight'] for p in d['parts']),1)
    if crit: assert math.isclose(d['matched_weight']/d['available_weight'],result['entity_coverage'])
print('PASS: all four ranking formulas and weighted entity coverage',flush=True)
# Verify against actual result fields (same retrieval code; mock embeddings only).
q='Find a supply agreement between SutroVax and Sutro Biopharma in May 2018 under California law'
out=search_contracts(DB,q,limit='All',embed_fn=lambda texts:np.array([[1.,1.+i/20] for i in range(len(texts))]))
assert out['semantic_used'] and out['results'][0]['document_id']=='CUAD_0464'
assert out['candidate_count']>20
for r in out['results']:
    assert math.isclose(relevance_breakdown(r,out['criteria'])['total'],r['score'],abs_tol=1e-12)
assert all(r['semantic'] is None for r in out['results'][20:])
print(f'PASS: exact score decomposition for all {len(out["results"])} returned candidates; simulated MiniLM top-20 reranking',flush=True)
