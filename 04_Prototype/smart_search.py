"""Natural-language contract retrieval. Lightweight lexical candidate generation,
NER-value matching and optional MiniLM passage reranking. No model is loaded here.
Scores are heuristic relevance, NOT confidence or probability of correctness.
"""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import calendar
import math
import re
import sqlite3
import unicodedata

import numpy as np
from search import parse_date

LABELS = ('AGREEMENT_TYPE', 'CONTRACT_PARTY', 'AGREEMENT_DATE', 'JURISDICTION')
WEIGHTS = {'AGREEMENT_TYPE': 1.5, 'CONTRACT_PARTY': 3.0, 'AGREEMENT_DATE': 2.5, 'JURISDICTION': 2.0}
STOP = set('a an the of and or to from in on at by for as with is are was were be been being that this those these it its which who what where when how can could would should i me my you your please find show search looking look want need give list retrieve document documents contract contracts agreement agreements about related involving between signed dated governed governing law laws under entered into executed regarding containing contain'.split())
SUFFIX = {'inc','incorporated','llc','llp','ltd','limited','corp','corporation','company','co','plc','gmbh','lp'}
MONTHS = '|'.join(calendar.month_name[1:]) + '|' + '|'.join(calendar.month_abbr[1:])
DATE_RE = re.compile(rf'\b(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?(?:{MONTHS})\.?\s*,?\s+\d{{4}}|(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s+\d{{4}}|(?:{MONTHS})\.?\s+\d{{4}})\b', re.I)
WORD_RE = re.compile(r'[^\W_]+', re.UNICODE)


def words(text):
    return WORD_RE.findall(unicodedata.normalize('NFKC', str(text)).casefold())


def phrase(text):
    return ' '.join(words(text))


def inside(short, long):
    return bool(short) and f' {short} ' in f' {long} '


def aliases(label, value):
    s = phrase(value)
    if not s:
        return set()
    variants = {s}
    if label == 'CONTRACT_PARTY':
        tokens = s.split()
        while tokens and tokens[-1] in SUFFIX:
            tokens.pop()
        if tokens and tokens[0] == 'the':
            tokens.pop(0)
        core = ' '.join(tokens)
        # Avoid obvious generic roles and extremely short abbreviations.
        if core in {'you','us','we','undersigned','party','parties','seller','buyer','racing','company','client','customer','licensee','licensor','supplier','distributor','sponsor','agent','owner','agreement','individual','consultant','manufacturer'} or len(core) < 4:
            return set()
        variants.add(core)
    elif label == 'JURISDICTION':
        variants.add(re.sub(r'^(?:the )?(?:state|commonwealth|province|territory) of ', '', s))
    elif label == 'AGREEMENT_TYPE':
        if s in {'agreement','contract','the agreement','this agreement','agreement accordingly'}:
            return set()
        if s.endswith(' agreement'):
            base = s[:-10].strip()
            if base:
                variants.update({base + ' contract', base + ' document'})
                # Allow shorthand such as "sponsorship" or "supply" only in context
                # or as part of a specific multiword agreement name.
                if len(base.split()) >= 2:
                    variants.add(base)
    return {v for v in variants if v and len(v) >= 4}


@dataclass(frozen=True)
class Criterion:
    label: str
    value: str
    query_text: str


def date_criteria(query):
    out, spans = [], []
    for m in DATE_RE.finditer(query):
        text = m.group()
        iso = parse_date(text)
        if not iso and re.fullmatch(rf'(?:{MONTHS})\.?\s+\d{{4}}', text, re.I):
            month, year = text.replace('.', '').split()
            month_num = next((i for i in range(1,13) if month.lower() in (calendar.month_name[i].lower(), calendar.month_abbr[i].lower())), None)
            iso = f'{year}-{month_num:02d}' if month_num else None
        if iso:
            out.append(Criterion('AGREEMENT_DATE', iso, text))
            spans.append(m.span())
    # Bare years are treated as dates only within a plausible range and not currency/quantity.
    for m in re.finditer(r'\b(?:19\d{2}|20\d{2})\b', query):
        if any(a <= m.start() < b for a,b in spans):
            continue
        if re.search(r'[$€£]\s*$|\b(?:usd|myr|rm|eur|gbp)\s*$', query[:m.start()], re.I):
            continue
        if re.match(r'\s*(?:dollars|units|shares|items|sponsors|people|usd|myr)\b|,\d', query[m.end():], re.I):
            continue
        out.append(Criterion('AGREEMENT_DATE', m.group(), m.group()))
    return list({c.value:c for c in out}.values())


def detect_criteria(query, entities):
    """Dictionary-based entity linking, not fresh GLiNER inference on the query."""
    q = phrase(query)
    candidates = defaultdict(set)
    for e in entities:
        label = e['label']
        if label == 'AGREEMENT_DATE':
            continue
        for alias in aliases(label, e['text']):
            if inside(alias, q):
                # Canonicalise query aliases; keep the longest matching query phrases.
                canon = alias
                if label == 'AGREEMENT_TYPE':
                    canon = re.sub(r' (?:contract|document)$', ' agreement', alias)
                    if not canon.endswith(' agreement') and not canon.endswith(' contract'):
                        canon += ' agreement'
                elif label == 'CONTRACT_PARTY':
                    canon = min(aliases(label, e['text']), key=lambda s: (len(s.split()),len(s),s))
                elif label == 'JURISDICTION':
                    canon = re.sub(r'^(?:the )?(?:state|commonwealth|province|territory) of ', '', alias)
                candidates[label].add((alias, canon))
    found = []
    for label, matches in candidates.items():
        kept = []
        for alias, canon in sorted(matches, key=lambda x: (-len(x[0].split()),-len(x[0]),x)):
            if any(inside(alias, longer) or canon == c for longer,c in kept):
                continue
            kept.append((alias,canon))
        for alias,canon in kept:
            found.append(Criterion(label,canon,alias))
    # Avoid treating a jurisdiction inside a company name as a separate criterion.
    found = [c for c in found if c.label != 'JURISDICTION' or not any(
        p.label == 'CONTRACT_PARTY' and inside(c.query_text,p.query_text) for p in found)]
    found += date_criteria(query)
    return sorted(found,key=lambda c:(LABELS.index(c.label), c.value))


def entity_matches(c, e):
    if c.label != e['label']:
        return False
    if c.label == 'AGREEMENT_DATE':
        norm = str(e['normalized_text'] or '')
        return norm == c.value or norm.startswith(c.value + '-')
    av = aliases(c.label,e['text'])
    if c.label == 'AGREEMENT_TYPE':
        return any(inside(c.value,a) for a in av)
    return c.value in av


def snippet(text, terms, weights):
    """Select a real passage near query terms, no generated text."""
    tokens = list(re.finditer(r'\S+', text))
    if not tokens:
        return '', 0.0
    # Rank short windows by unique query-term IDF, not repeated boilerplate.
    best = (-1.0, 0, 0)
    for start in range(0,len(tokens),35):
        end = min(start+85,len(tokens))
        found = set(words(text[tokens[start].start():tokens[end-1].end()])) & terms
        score = sum(weights[t] for t in found)
        if score > best[0]:
            best = (score,start,end)
        if end == len(tokens):
            break
    _,a,b = best
    return ' '.join(text[tokens[a].start():tokens[b-1].end()].split()), best[0]


def search_contracts(db_path, query, *, split=None, limit=5, require_all=False, embed_fn=None):
    """Fresh SQLite read per query; optional existing model callback on <= 20 passages.
    Retrieval scores combine entity coverage, IDF-weighted page BM25 and cosine similarity.
    Only lexical/entity candidates can be reranked. No complete semantic corpus index.
    """
    query = str(query).strip()[:600]
    terms = set(words(query)) - STOP - SUFFIX
    # Keep query cost bounded. Ignore punctuation and one-letter query noise.
    terms = set(sorted(t for t in terms if len(t)>1)[:60])
    if not query or not terms:
        return dict(criteria=[],results=[],candidate_count=0,semantic_used=False,semantic_error=None,semantic_shortlist_count=0,reason='Enter a more specific contract description.')
    with closing(sqlite3.connect(db_path)) as con:
        con.row_factory = sqlite3.Row
        # One transaction gives a coherent snapshot during concurrent mutations.
        con.execute('BEGIN')
        where = ' WHERE split=?' if split else ''
        args = (split,) if split else ()
        docs = {r['document_id']:dict(r) for r in con.execute('SELECT document_id,filename,split,n_pages,text_hash FROM documents'+where,args)}
        es = [dict(r) for r in con.execute("SELECT document_id,label,text,normalized_text,page_number FROM entities WHERE source='ner_model'") if r['label'] in LABELS]
        criteria = detect_criteria(query,es)
        matches = defaultdict(dict)
        for e in es:
            if e['document_id'] not in docs:
                continue
            for i,c in enumerate(criteria):
                if entity_matches(c,e):
                    matches[e['document_id']].setdefault(i,[]).append(e)
        # Stream pages, retain only matched pages and their compact counts.
        pattern = re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(t) for t in sorted(terms,key=lambda x:(-len(x),x)))+r')(?!\w)',re.I)
        page_rows = []
        df = Counter(); n_pages = total_len = 0
        sql = 'SELECT p.document_id,p.page_number,p.text FROM pages p JOIN documents d USING(document_id)'
        if split: sql += ' WHERE d.split=?'
        for r in con.execute(sql,args):
            text = unicodedata.normalize('NFKC',r['text'] or '').casefold()
            length = max(1,len(WORD_RE.findall(text)))
            n_pages += 1; total_len += length
            hits = Counter(m.group() for m in pattern.finditer(text))
            if hits:
                df.update(hits.keys()); page_rows.append((r['document_id'],r['page_number'],length,hits))
        avg_len = max(1,total_len/max(n_pages,1))
        idf = {t: math.log(1+(n_pages-df[t]+.5)/(df[t]+.5)) for t in terms}
        max_idf = sum(idf.values()) or 1
        doc_pages = defaultdict(list); doc_terms = defaultdict(set)
        for doc,p,length,hits in page_rows:
            bm = sum(idf[t]*n*2.2/(n+1.2*(.25+.75*length/avg_len)) for t,n in hits.items())
            doc_pages[doc].append((bm,p)); doc_terms[doc].update(hits)
        candidate_ids = set(doc_pages) | set(matches)
        ranked = []
        total_weight = sum(WEIGHTS[c.label] for c in criteria)
        for doc in candidate_ids:
            if require_all and criteria and len(matches[doc]) != len(criteria):
                continue
            coverage = sum(WEIGHTS[criteria[i].label] for i in matches[doc])/total_weight if total_weight else 0.0
            top = sorted(doc_pages[doc],key=lambda t:(-t[0],t[1]))[:2]
            # Bounded lexical score: best-page BM25 + unique term coverage across pages.
            lexical = .6*min(1,(top[0][0] if top else 0)/(1.7*max_idf)) + .4*sum(idf[t] for t in doc_terms[doc])/max_idf
            score = .70*coverage+.30*lexical if criteria else lexical
            if score > 0:
                ranked.append(dict(**docs[doc],score=score,entity_coverage=coverage,lexical=lexical,semantic=None,criteria_matches=matches[doc],top_pages=[p for _,p in top]))
        ranked.sort(key=lambda d:(-d['score'],d['document_id']))
        candidate_count=len(ranked)
        # Keep all candidates when requested. Only the first 20 may be reranked.
        # Extract at most two short passages per retained document.
        result_limit = candidate_count if limit is None or limit == 'All' else max(1, int(limit))
        ranked = ranked[:max(result_limit, 20 if embed_fn else 0)]
        for d in ranked:
            pages = d['top_pages'] or [e['page_number'] for vals in d['criteria_matches'].values() for e in vals if e['page_number']][:1] or [1]
            evidence=[]
            for p in dict.fromkeys(pages):
                row=con.execute('SELECT text FROM pages WHERE document_id=? AND page_number=?',(d['document_id'],p)).fetchone()
                if row:
                    passage,_=snippet(row[0],terms,idf)
                    if passage: evidence.append((p,passage))
            d['evidence']=evidence
            d['matched_pairs']=sorted({(e['label'],e['text']) for vals in d['criteria_matches'].values() for e in vals})
            d['match_pages']=sorted({e['page_number'] for vals in d['criteria_matches'].values() for e in vals if e['page_number']} | {p for p,_ in evidence})
            d['matched_terms']=sorted(doc_terms[d['document_id']], key=lambda t:(-idf[t],t))
    semantic_used=False; semantic_error=None; semantic_shortlist_count=0
    if embed_fn and ranked:
        try:
            shortlist = ranked[:20]
            texts=[query]+[d['evidence'][0][1] if d['evidence'] else d['filename'] for d in shortlist]
            v=np.asarray(embed_fn(texts),dtype=np.float32)
            if v.ndim!=2 or v.shape[0]!=len(texts) or not np.isfinite(v).all():
                raise ValueError('Invalid embedding shape or values')
            v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
            sims=np.clip(v[1:]@v[0],0,1)
            for d,s in zip(shortlist,sims):
                d['semantic']=float(s)
                d['score']=(.65*d['entity_coverage']+.20*d['lexical']+.15*float(s) if criteria else .70*d['lexical']+.30*float(s))
            # Compare semantic scores only within the reranked shortlist.
            # The remaining candidates keep their original lexical/entity order.
            shortlist.sort(key=lambda d:(-d['score'],d['document_id']))
            ranked = shortlist + ranked[len(shortlist):]
            semantic_shortlist_count=len(shortlist)
            semantic_used=True
        except Exception as exc:
            semantic_error=type(exc).__name__
    return dict(criteria=criteria,results=ranked[:result_limit],candidate_count=candidate_count,semantic_used=semantic_used,semantic_error=semantic_error,semantic_shortlist_count=semantic_shortlist_count,reason=None)
