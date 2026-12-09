"""On-demand, bounded TextRank extractive summaries of stored PDF/OCR page text.
No new neural model or external service. Sentence offsets refer to SQLite page text.
"""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import math
import re
import sqlite3

import numpy as np

from smart_search import WEIGHTS

MAX_CANDIDATES = 240
MAX_SUMMARY_SENTENCES = 5
DAMPING = .85
WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set('a an the and or to of in for by at on with as from is are was were be been being it its that this these those which who whose shall will may must can could would should such any all each other than not no if then there here thereto thereof herein hereunder pursuant including agreement party parties'.split())
# Do not split company suffixes, titles, initials, common legal abbreviations,
# decimal numbers or dotted section numbers. Split at page boundaries regardless.
ABBREV = re.compile(r'\b(?:inc|corp|co|ltd|llc|llp|mr|mrs|ms|dr|jr|sr|no|nos|sec|art|e\.g|i\.e|u\.s|u\.k|st|ave|blvd|vs|etc|fig|ex|[A-Z])\.$', re.I)
BOUNDARY = re.compile(r'[.!?]+[”’\"\')\]]*(?=\s+|$)')

@dataclass(frozen=True)
class Sentence:
    page: int
    start: int
    end: int
    text: str


def terms(text):
    return [w for w in WORD.findall(text.casefold()) if len(w)>1 and w not in STOP]


def sentences(page, text):
    """Yield contiguous source spans; never paraphrase or silently rewrite text."""
    start = 0
    for match in BOUNDARY.finditer(text):
        end = match.end()
        prefix = text[max(start,end-30):end].rstrip('”’\"\')]')
        if ABBREV.search(prefix) and end < len(text):
            continue
        # Skip single-letter subsection markers (A., B.) and numeric headings.
        if re.fullmatch(r'\s*(?:\d+|[A-Za-z]|\([A-Za-z0-9]+\))\.', text[start:end]):
            start = end
            continue
        a = start
        while a < end and text[a].isspace(): a += 1
        # Leading title lines / page numbers are not sentences. Retain exact offsets.
        while '\n' in text[a:end]:
            line_end = text.index('\n', a, end)
            line = text[a:line_end].strip()
            if line and (re.fullmatch(r'(?:exhibit\s+[\w.]+|\d+|page\s+\d+(?:\s+of\s+\d+)?)',line,re.I)
                         or (len(line.split()) <= 12 and line.isupper() and not re.search(r'[.!?]',line))):
                a = line_end+1
                while a < end and text[a].isspace(): a+=1
            else:
                break
        raw = text[a:end]
        words = WORD.findall(raw)
        # Avoid headings, tiny fragments, giant OCR runs and obvious redaction-only blocks.
        if 9 <= len(words) <= 115 and len(raw) <= 1150 and len(terms(raw)) >= 5 and sum(c.isalpha() for c in raw) >= 30:
            yield Sentence(page,a,end,raw)
        start = end


def sample_candidates(items, limit=MAX_CANDIDATES):
    """Evenly sample the ordered candidate pool so long contracts are not prefix-only."""
    if len(items) <= limit:
        return items
    return [items[(i*(len(items)-1))//(limit-1)] for i in range(limit)]


def summarize_pages(pages, count=MAX_SUMMARY_SENTENCES):
    """TF-IDF cosine graph + weighted PageRank (TextRank) + diversity selection.
    A maximum of 240 unique candidate sentences is ranked. Output is in source order.
    Sentence segmentation is heuristic; cross-page fragments may not be included.
    """
    count = max(1,min(int(count),MAX_SUMMARY_SENTENCES))
    unique = set(); candidates=[]
    for page, text in sorted(pages, key=lambda p:p[0]):
        for s in sentences(page,text or ''):
            normalized=' '.join(WORD.findall(s.text.casefold()))
            if normalized not in unique:
                unique.add(normalized); candidates.append(s)
    total=len(candidates)
    pool=sample_candidates(candidates)
    n=len(pool)
    if not n:
        return dict(sentences=[],candidate_count=total,ranked_count=0)
    counts=[Counter(terms(s.text)) for s in pool]
    df=Counter(w for c in counts for w in c)
    postings=defaultdict(list)
    for i,c in enumerate(counts):
        v={w:(1+math.log(f))*(1+math.log((1+n)/(1+df[w]))) for w,f in c.items()}
        norm=math.sqrt(sum(x*x for x in v.values())) or 1
        for w,x in v.items(): postings[w].append((i,x/norm))
    graph=np.zeros((n,n),dtype=np.float64)
    for entries in postings.values():
        ids=np.array([i for i,_ in entries]); vals=np.array([v for _,v in entries])
        graph[np.ix_(ids,ids)] += np.outer(vals,vals)
    np.fill_diagonal(graph,0)
    # Remove tiny edges; dangling vertices distribute their mass uniformly.
    graph[graph<.08]=0
    sums=graph.sum(axis=1)
    trans=graph/np.maximum(sums[:,None],1e-12)
    trans[sums==0]=1/n
    rank=np.full(n,1/n)
    for _ in range(60):
        nxt=(1-DAMPING)/n+DAMPING*(trans.T@rank)
        if np.abs(nxt-rank).sum()<1e-8:
            rank=nxt; break
        rank=nxt
    # Reduce redundant near-duplicate sentences (not a separate learned model).
    scaled=rank/max(rank.max(),1e-12)
    chosen=[]; remaining=set(range(n))
    while remaining and len(chosen)<count:
        def value(i):
            similarity=max((graph[i,j] for j in chosen),default=0)
            return (.8*scaled[i]-.2*similarity,-i)
        i=max(remaining,key=value); remaining.remove(i)
        if any(graph[i,j]>.85 for j in chosen): continue
        chosen.append(i)
    result=[dict(page=pool[i].page,start=pool[i].start,end=pool[i].end,text=pool[i].text)
            for i in sorted(chosen,key=lambda i:(pool[i].page,pool[i].start))]
    return dict(sentences=result,candidate_count=total,ranked_count=n)


def document_summary(db_path, document_id, text_hash):
    """Read one coherent SQLite snapshot, protecting against reused uploaded IDs."""
    with closing(sqlite3.connect(db_path)) as con:
        con.execute('BEGIN')
        row=con.execute('SELECT text_hash FROM documents WHERE document_id=?',(document_id,)).fetchone()
        if row is None or row[0]!=text_hash:
            raise ValueError('Document has changed or been deleted')
        pages=con.execute('SELECT page_number,text FROM pages WHERE document_id=? ORDER BY page_number',(document_id,)).fetchall()
    return summarize_pages(pages)


def relevance_breakdown(result, criteria):
    """Explain the existing score exactly; do not recompute/change ranking decisions."""
    semantic=result['semantic'] is not None
    if criteria:
        weights=(.65,.20,.15) if semantic else (.70,.30,0.)
    else:
        weights=(0.,.70,.30) if semantic else (0.,1.,0.)
    names=('Weighted entity coverage','Keyword relevance','Semantic similarity')
    values=(result['entity_coverage'],result['lexical'],result['semantic'])
    parts=[dict(component=name,value=float(v),weight=w,contribution=w*float(v))
           for name,v,w in zip(names,values,weights) if w and v is not None]
    matched=result['criteria_matches']
    details=[dict(label=c.label,requested=c.query_text,weight=WEIGHTS[c.label],matched=i in matched)
             for i,c in enumerate(criteria)]
    return dict(parts=parts,criteria=details,total=sum(p['contribution'] for p in parts),
                matched_weight=sum(c['weight'] for c in details if c['matched']),
                available_weight=sum(c['weight'] for c in details),semantic=semantic)
