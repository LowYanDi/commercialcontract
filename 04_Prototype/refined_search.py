"""Optional cross-category and page-text search; original typed search is unchanged."""
from search import LABELS
from database import normalize

ALL = 'ALL_ENTITIES'
TEXT = 'FULL_TEXT'


def _merge(outputs, mode):
    docs = {}
    values = []
    for label, out in outputs:
        if out['mode'] != mode:
            continue
        values.extend((label, *v) for v in out['similar_values'])
        for r in out['results']:
            d = docs.setdefault(r['document_id'], {**r, 'matched': [], 'matched_pairs': []})
            d['score'] = max(d['score'], r['score'])
            for text in r['matched']:
                if text not in d['matched']:
                    d['matched'].append(text)
                if (label, text) not in d['matched_pairs']:
                    d['matched_pairs'].append((label, text))
    return sorted(docs.values(), key=lambda d: (-d['score'], d['document_id'])), sorted(values, key=lambda v: -v[2])


def full_text(engine, query, split=None):
    q = ' '.join(query.split()).casefold()
    if not q:
        return {'mode':'NONE','results':[],'similar_values':[]}
    sql = 'SELECT p.document_id,p.page_number,p.text,d.filename,d.split FROM pages p JOIN documents d USING(document_id)'
    args = []
    if split:
        sql += ' WHERE d.split=?'
        args.append(split)
    docs = {}
    for r in engine.con.execute(sql+' ORDER BY p.document_id,p.page_number', args):
        text = ' '.join(r['text'].split())
        pos = text.casefold().find(q)
        if pos < 0:
            continue
        d = docs.setdefault(r['document_id'], dict(document_id=r['document_id'], filename=r['filename'], split=r['split'],
            matched=[' '.join(query.split())], match_type='text', score=0, hits=[]))
        d['score'] += 1
        if len(d['hits']) < 3:
            d['hits'].append((r['page_number'], text[max(0,pos-70):pos+len(q)+100]))
    rows = sorted(docs.values(), key=lambda d: (-d['score'],d['document_id']))
    return {'mode':'TEXT' if rows else 'NONE','results':rows,'similar_values':[]}


def run_search(engine, label, query, split=None, max_docs=15, filters=(), use_semantic=True):
    # Collect candidates before limiting results, so additional filters cannot hide valid later matches.
    limit = engine.con.execute('SELECT COUNT(*) FROM documents').fetchone()[0]
    if label == TEXT:
        out = full_text(engine, query, split)
    elif label == ALL:
        sql = 'SELECT DISTINCT e.label FROM entities e JOIN documents d USING(document_id) WHERE 1=1'
        args = []
        if engine.source:
            sql += ' AND e.source=?'
            args.append(engine.source)
        if split:
            sql += ' AND d.split=?'
            args.append(split)
        available = {r[0] for r in engine.con.execute(sql, args)}
        labels = [l for l in LABELS if l in available]
        exact = [(l,engine.search(l,query,split=split,max_docs=limit,use_semantic=False)) for l in labels]
        rows, values = _merge(exact, 'EXACT')
        mode = 'EXACT' if rows else 'NONE'
        if not rows and use_semantic:
            similar = [(l,engine.search(l,query,split=split,max_docs=limit,use_exact=False)) for l in labels]
            rows, values = _merge(similar, 'SIMILAR')
            mode = 'SIMILAR' if rows else 'NONE'
        out = {'mode':mode,'results':rows,'similar_values':values}
    else:
        if engine._entities(label, split, engine.source):
            out = engine.search(label,query,split=split,max_docs=limit,use_semantic=use_semantic)
        else:
            out = {'mode':'NONE','results':[],'similar_values':[]}
    rows = out['results']
    for flabel, value in filters:
        if value.strip():
            exact = engine.search(flabel,value,split=split,max_docs=limit,use_semantic=False)
            allowed = {r['document_id']: r['matched'] for r in exact['results']}
            rows = [r for r in rows if r['document_id'] in allowed]
            for r in rows:
                pairs = r.setdefault('filter_pairs', [])
                for text in allowed[r['document_id']]:
                    if (flabel, text) not in pairs:
                        pairs.append((flabel, text))
    values = out['similar_values']
    if filters and values:
        counts = {}
        for r in rows:
            for l, text in r.get('matched_pairs', [(label,t) for t in r['matched']]):
                counts.setdefault((l,normalize(l,text)),set()).add(r['document_id'])
        adjusted = []
        for v in values:
            l,text,score,_ = v if label == ALL else (label,*v)
            n = len(counts.get((l,normalize(l,text)), ()))
            if n:
                adjusted.append((l,text,score,n) if label == ALL else (text,score,n))
        values = adjusted
    return {**out,'similar_values':values,'mode':out['mode'] if rows else 'NONE','total':len(rows),'results':rows[:max_docs]}
