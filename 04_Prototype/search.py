"""
search.py  (Member 3: Database, Semantic Search & Interface)

Two-stage search over the SQLite database built by database.py:

  1. EXACT   every token of the (normalised) query appears in a stored entity value
             e.g. "supply agreement" matches "SUPPLY AGREEMENT" and "Master Supply Agreement"
  2. SIMILAR if nothing is exact, embed the query and compare it with the UNIQUE values of that
             label (all-MiniLM-L6-v2, cosine similarity); keep the top values above `floor`,
             then return the documents that contain them
  3. NONE    nothing above the floor

Searching unique values (hundreds) instead of whole contracts (thousands of pages) keeps it fast.
Pass split="development" while tuning. Use the "evaluation" split only for final results.

Usage:
    from search import ContractSearch
    s = ContractSearch("contracts.db")
    out = s.search("AGREEMENT_TYPE", "product supply contract", split="development")
    out["mode"], out["results"][:3]
"""
import re
import sqlite3
from datetime import datetime

import numpy as np

from database import normalize, to_iso

LABELS = ["AGREEMENT_TYPE", "CONTRACT_PARTY", "AGREEMENT_DATE", "JURISDICTION",
          "EFFECTIVE_DATE", "EXPIRATION_DATE", "RENEWAL_TERM"]
DATE_LABELS = {"AGREEMENT_DATE", "EFFECTIVE_DATE", "EXPIRATION_DATE"}


STOP = {"the", "of", "a", "an", "state", "commonwealth"}   # so "state of new york" matches "New York"


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def parse_date(q):
    """Return an ISO date for a fully specified date ('15 March 2020', '3/15/20'), else None.
    A bare year such as '2020' is NOT parsed; it is handled as a token match instead."""
    q = q.strip()
    iso = to_iso(q)
    if iso:
        return iso
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", q):
        return q
    try:
        from dateutil import parser
        a = parser.parse(q, default=datetime(1900, 1, 1))
        b = parser.parse(q, default=datetime(1901, 2, 2))
        return a.date().isoformat() if a == b else None     # differ -> some part was missing
    except Exception:
        return None


class ContractSearch:
    def __init__(self, db_path, model_name="all-MiniLM-L6-v2", embed_fn=None, floor=0.40, source=None):
        self.con = sqlite3.connect(db_path, check_same_thread=False)   # Streamlit reruns on other threads (read-only use)
        self.con.row_factory = sqlite3.Row
        self.model_name = model_name
        self._embed_fn = embed_fn          # inject a function in tests; default loads sentence-transformers
        self.floor = floor
        self.source = source              # default entity source: 'ner_model', 'cuad_reference' or None (both)
        self._values_cache = {}

    # ------------------------------------------------------------ helpers
    def _embed(self, texts):
        if self._embed_fn is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.model_name)
            self._embed_fn = lambda t: model.encode(list(t), show_progress_bar=False)
        v = np.asarray(self._embed_fn(list(texts)), dtype="float32")
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def _entities(self, label, split, source=None):
        sql = ("SELECT e.entity_id, e.document_id, e.text, e.normalized_text, d.filename, d.split "
               "FROM entities e JOIN documents d USING(document_id) WHERE e.label = ?")
        args = [label]
        if split:
            sql += " AND d.split = ?"
            args.append(split)
        if source:                       # 'cuad_reference' or 'ner_model'
            sql += " AND e.source = ?"
            args.append(source)
        return self.con.execute(sql, args).fetchall()

    def _values(self, label, split, source=None):
        """Unique normalised values of one label, with their embeddings (cached)."""
        key = (label, split, source)
        if key not in self._values_cache:
            rows = self._entities(label, split, source)
            counts = {}
            for r in rows:
                v = counts.setdefault(r["normalized_text"], {"shown": r["text"], "docs": set()})
                v["docs"].add(r["document_id"])
            norms = list(counts)
            self._values_cache[key] = {
                "norms": norms,
                "shown": [counts[n]["shown"] for n in norms],
                "n_docs": [len(counts[n]["docs"]) for n in norms],
                "emb": self._embed(norms),
            }
        return self._values_cache[key]

    @staticmethod
    def _group(rows, match_type, scores, max_docs):
        """One result per document, with every matched entity value."""
        docs = {}
        for r in rows:
            d = docs.setdefault(r["document_id"], {
                "document_id": r["document_id"], "filename": r["filename"], "split": r["split"],
                "matched": [], "match_type": match_type, "score": 0.0})
            if r["text"] not in d["matched"]:
                d["matched"].append(r["text"])
            d["score"] = max(d["score"], scores.get(r["normalized_text"], 1.0))
        out = sorted(docs.values(), key=lambda d: (-d["score"], d["document_id"]))
        return out[:max_docs]

    def clear_cache(self):
        """Forget the cached value embeddings (call after documents were added to the database)."""
        self._values_cache.clear()

    def semantic_values(self, label, query, split=None, k=5, source=None):
        """Raw nearest values with cosine scores, no floor and no exact stage.
        Used for threshold experiments: [(value, score, n_contracts), ...]"""
        source = source or self.source
        vals = self._values(label, split, source)
        if not vals["norms"]:
            return []
        qn = normalize(label, query.strip())
        sims = vals["emb"] @ self._embed([qn])[0]
        return [(vals["shown"][i], float(sims[i]), vals["n_docs"][i]) for i in np.argsort(-sims)[:k]]

    # ------------------------------------------------------------ main entry
    def search(self, label, query, split=None, max_docs=50, k_values=5, floor=None,
               source=None, use_exact=True, use_semantic=True):
        """use_exact / use_semantic switch the stages off (used to compare systems in the evaluation).
        source restricts the entities searched: 'cuad_reference' or 'ner_model' (default: both)."""
        floor = self.floor if floor is None else floor
        source = source or self.source
        q = query.strip()
        if not q:
            return {"mode": "NONE", "query": q, "results": [], "similar_values": []}

        qn = (parse_date(q) if label in DATE_LABELS else None) or normalize(label, q)
        qt = _tokens(qn)
        if not qt:                                     # e.g. "the state of"
            return {"mode": "NONE", "query": qn, "results": [], "similar_values": []}
        rows = self._entities(label, split, source)

        # stage 1: exact
        if use_exact:
            exact = [r for r in rows if qt <= _tokens(r["normalized_text"])]
            if exact:
                return {"mode": "EXACT", "query": qn, "similar_values": [],
                        "results": self._group(exact, "exact", {}, max_docs)}

        # dates have no useful semantic neighbour
        if label in DATE_LABELS or not use_semantic:
            return {"mode": "NONE", "query": qn, "results": [], "similar_values": []}

        # stage 2: semantic fallback over unique values
        vals = self._values(label, split, source)
        if not vals["norms"]:
            return {"mode": "NONE", "query": qn, "results": [], "similar_values": []}
        sims = vals["emb"] @ self._embed([qn])[0]
        order = np.argsort(-sims)[:k_values]
        keep = [i for i in order if sims[i] >= floor]
        if not keep:
            return {"mode": "NONE", "query": qn, "results": [], "similar_values": []}

        score_by_norm = {vals["norms"][i]: float(sims[i]) for i in keep}
        similar_rows = [r for r in rows if r["normalized_text"] in score_by_norm]
        return {
            "mode": "SIMILAR", "query": qn,
            "similar_values": [(vals["shown"][i], float(sims[i]), vals["n_docs"][i]) for i in keep],
            "results": self._group(similar_rows, "similar", score_by_norm, max_docs),
        }


if __name__ == "__main__":
    import sys
    db = sys.argv[1] if len(sys.argv) > 1 else "contracts.db"
    s = ContractSearch(db)
    for label, q in [("AGREEMENT_TYPE", "supply agreement"), ("AGREEMENT_TYPE", "product supply contract"),
                     ("JURISDICTION", "nevada"), ("CONTRACT_PARTY", "office chair")]:
        out = s.search(label, q, split="development")
        print(f"\n{label} | {q!r} -> {out['mode']} ({len(out['results'])} documents)")
        for v in out["similar_values"]:
            print("   similar value:", v)
        for r in out["results"][:3]:
            print("  ", r["document_id"], r["matched"], round(r["score"], 2))
