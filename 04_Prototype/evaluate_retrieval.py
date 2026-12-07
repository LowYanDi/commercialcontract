"""
evaluate_retrieval.py  (Member 3: retrieval evaluation)

Question answered: when a user types a natural query for a kind of contract, does the system
return contracts of that kind?

GROUND TRUTH (independent of the search text)
    CUAD's authors sorted the PDFs into contract-type folders (Supply, Distributor, Hosting, ...).
    The folder name is in documents.pdf_path. We use it as the human relevance label and search
    the contract TITLES (AGREEMENT_TYPE). A query is relevant to every contract in its folder.

SYSTEMS COMPARED
    exact only     the keyword-style baseline (stage 1 only)
    semantic only  embedding similarity only (stage 2 only)
    hybrid         exact first, semantic fallback (the system we built)

METRICS (per query, then averaged; a query with no results counts as 0)
    answered   share of queries that returned at least one contract
    Hit@5      a relevant contract appears in the top 5
    P@5        precision of the returned top 5 (denominator = number actually returned, max 5)
    R@20       share of the relevant contracts found in the top 20
    MRR        1 / rank of the first relevant contract
    FPR        share of UNRELATED queries (office chair, banana, ...) that wrongly returned results

RULES (assignment): tune on the DEVELOPMENT split only. The EVALUATION split is run once,
with --final, after floor and k are chosen.

Usage:
    python evaluate_retrieval.py --db contracts.db --split development --sweep
    python evaluate_retrieval.py --db contracts.db --split evaluation --final --floor 0.5 --k 5
    # with Member 2's NER predictions as the searched entities (the real end-to-end test):
    python evaluate_retrieval.py --db contracts.db --split development --source ner_model --sweep
    python evaluate_retrieval.py --db contracts.db --split development --source ner_model --entity-eval
"""
import argparse
from pathlib import Path

import pandas as pd

from search import ContractSearch

# ---------------------------------------------------------------- ground-truth categories
CANON = {   # CUAD folder name -> category used here (merges duplicate folders)
    "Affiliate Agreement": "Affiliate", "Affiliate_Agreements": "Affiliate",
    "Endorsement Agreement": "Endorsement",
    "Joint Venture _ Filing": "Joint Venture",
    "License_Agreements": "License", "Co_Branding": "Co-Branding",
    "Agency Agreements": "Agency", "Consulting Agreements": "Consulting",
    "Non_Compete_Non_Solicit": "Non-Compete", "IP": "Intellectual Property",
}

# Queries a user might type. Written BEFORE looking at any results and then kept fixed.
QUERIES = {
    "Maintenance": ["maintenance and support services", "software support contract"],
    "License": ["software license agreement", "licensing deal for patents"],
    "Distributor": ["distribution agreement", "exclusive distributor contract"],
    "Strategic Alliance": ["strategic partnership agreement", "alliance between two companies"],
    "Sponsorship": ["sponsorship deal", "event sponsor contract"],
    "Development": ["product development agreement", "joint development contract"],
    "Service": ["services agreement", "service provider contract"],
    "Collaboration": ["research collaboration agreement", "cooperation between companies"],
    "Co-Branding": ["co-branding agreement", "joint branding and marketing"],
    "Hosting": ["website hosting agreement", "cloud hosting services"],
    "Outsourcing": ["outsourcing agreement", "outsourced services contract"],
    "Supply": ["product supply contract", "supplier agreement for goods"],
    "Intellectual Property": ["intellectual property agreement", "IP assignment contract"],
    "Marketing": ["marketing agreement", "advertising cooperation"],
    "Manufacturing": ["manufacturing agreement", "contract manufacturer"],
    "Franchise": ["franchise agreement", "franchisee contract"],
    "Endorsement": ["celebrity endorsement agreement", "brand ambassador contract"],
    "Joint Venture": ["joint venture agreement", "JV between two companies"],
    "Agency": ["agency agreement", "sales agent contract"],
    "Transportation": ["transportation contract", "freight shipping agreement"],
    "Reseller": ["reseller agreement", "authorized resale of products"],
    "Promotion": ["promotion agreement", "promotional services contract"],
    "Consulting": ["consulting agreement", "consultant services contract"],
    "Affiliate": ["affiliate agreement", "affiliate marketing program"],
    "Non-Compete": ["non-compete agreement", "non-solicitation contract"],
}
UNRELATED = ["office chair", "banana", "toyota camry", "a4 printer paper", "birthday cake recipe",
             "football match tickets", "garden hose", "wedding photographer"]

SYSTEMS = {
    "exact only": dict(use_semantic=False),
    "semantic only": dict(use_exact=False),
    "hybrid (ours)": dict(),
}


def load_categories(con):
    """document_id -> (category, split), from the CUAD folder in pdf_path."""
    out = {}
    for did, path, split in con.execute("SELECT document_id, pdf_path, split FROM documents"):
        if split == "uploaded":                      # user uploads have no CUAD contract-type folder
            continue
        folder = path.split("/")[5]
        out[did] = (CANON.get(folder, folder), split)
    return out


# ---------------------------------------------------------------- metrics
def score_query(ranked, relevant):
    top5 = ranked[:5]
    hits5 = [d for d in top5 if d in relevant]
    rank = next((i for i, d in enumerate(ranked, 1) if d in relevant), None)
    return {
        "answered": 1.0 if ranked else 0.0,
        "Hit@5": 1.0 if hits5 else 0.0,
        "P@5": len(hits5) / len(top5) if top5 else 0.0,
        "R@20": len([d for d in ranked[:20] if d in relevant]) / len(relevant),
        "MRR": 1.0 / rank if rank else 0.0,
    }


def run_one(engine, query, split, floor, k, **flags):
    out = engine.search("AGREEMENT_TYPE", query, split=split, max_docs=50, floor=floor, k_values=k, **flags)
    return [r["document_id"] for r in out["results"]]


def evaluate(engine, split, floor, k, systems=None):
    """Per-query table (one row per query and system) and a false-positive table."""
    cats = load_categories(engine.con)
    relevant = {}
    for did, (cat, sp) in cats.items():
        if sp == split:
            relevant.setdefault(cat, set()).add(did)

    rows, fp = [], []
    for name, flags in (systems or SYSTEMS).items():
        for cat, queries in QUERIES.items():
            rel = relevant.get(cat, set())
            if not rel:                               # category has no contracts in this split
                continue
            for q in queries:
                ranked = run_one(engine, q, split, floor, k, **flags)
                rows.append({"system": name, "category": cat, "query": q, "n_relevant": len(rel),
                             "n_returned": len(ranked), **score_query(ranked, rel)})
        for q in UNRELATED:
            fp.append({"system": name, "query": q,
                       "returned_anything": bool(run_one(engine, q, split, floor, k, **flags))})
    return pd.DataFrame(rows), pd.DataFrame(fp)


def summarise(per_query, fp):
    summary = per_query.groupby("system")[["answered", "Hit@5", "P@5", "R@20", "MRR"]].mean()
    summary["FPR"] = fp.groupby("system")["returned_anything"].mean()
    summary["queries"] = per_query.groupby("system").size()
    order = [s for s in SYSTEMS if s in summary.index]
    return summary.loc[order].round(2)


def sweep(engine, split, floors=(0.3, 0.4, 0.5, 0.6), ks=(5, 10)):
    """Hybrid system over a grid of floor and k. Use the development split only."""
    rows = []
    for k in ks:
        for floor in floors:
            pq, fp = evaluate(engine, split, floor, k, systems={"hybrid (ours)": {}})
            s = summarise(pq, fp).iloc[0]
            rows.append({"floor": floor, "k_values": k, **s[["answered", "Hit@5", "P@5", "R@20", "MRR", "FPR"]]})
    return pd.DataFrame(rows).round(2)


# ---------------------------------------------------------------- entity retrieval (NER-ready)
def evaluate_entity_retrieval(engine, label, split, source, n=40, seed=0):
    """Queries are values taken from the CUAD reference answers; the relevant contracts are those whose
    REFERENCE value is the same. `source` is what the search runs over.
      source='cuad_reference' -> sanity check of the exact-match logic only
      source='ner_model'      -> real test of Member 2's extraction as seen through retrieval"""
    con = engine.con
    rows = con.execute(
        "SELECT e.document_id, e.text, e.normalized_text FROM entities e JOIN documents d USING(document_id) "
        "WHERE e.label = ? AND e.source = 'cuad_reference' AND d.split = ?", (label, split)).fetchall()
    truth = {}
    for r in rows:
        truth.setdefault(r["normalized_text"], {"query": r["text"], "docs": set()})["docs"].add(r["document_id"])
    keys = sorted(truth)
    sample = pd.Series(keys).sample(min(n, len(keys)), random_state=seed).tolist()

    out = []
    for key in sample:
        rel = truth[key]["docs"]
        res = engine.search(label, truth[key]["query"], split=split, max_docs=500, source=source,
                            use_semantic=False)
        got = {r["document_id"] for r in res["results"]}
        tp = len(got & rel)
        out.append({"precision": tp / len(got) if got else 0.0, "recall": tp / len(rel)})
    return pd.DataFrame(out).mean().round(3).to_dict() | {"queries": len(out)}


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="contracts.db")
    ap.add_argument("--split", choices=["development", "evaluation"], default="development")
    ap.add_argument("--floor", type=float, default=0.40)
    ap.add_argument("--k", type=int, default=5, help="how many similar values the fallback uses")
    ap.add_argument("--sweep", action="store_true", help="grid over floor and k (development only)")
    ap.add_argument("--final", action="store_true", help="required to run the evaluation split")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--source", choices=["ner_model", "cuad_reference"], default=None,
                    help="which entities the search runs over (default: both). Use ner_model for the real system.")
    ap.add_argument("--entity-eval", action="store_true",
                    help="exact-match retrieval of CUAD reference values through the chosen --source")
    a = ap.parse_args()

    if a.split == "evaluation" and not a.final:
        raise SystemExit("The evaluation split is held out. Choose floor and k on development first, "
                         "then run once with --final.")
    if a.split == "evaluation" and a.sweep:
        raise SystemExit("Do not sweep parameters on the evaluation split.")

    engine = ContractSearch(a.db, source=a.source)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(exist_ok=True)

    if a.entity_eval:
        src = a.source or "ner_model"
        rows = []
        for label in ["AGREEMENT_TYPE", "CONTRACT_PARTY", "AGREEMENT_DATE", "JURISDICTION"]:
            rows.append({"label": label, **evaluate_entity_retrieval(engine, label, a.split, src, n=100)})
        table = pd.DataFrame(rows)
        print(f"\nEntity retrieval | split {a.split} | search runs over: {src}\n")
        print(table.to_string(index=False))
        table.to_csv(out_dir / f"entity_retrieval_{src}_{a.split}.csv", index=False)
        return

    if a.sweep:
        table = sweep(engine, a.split)
        print("\nHybrid system, development split (pick floor and k, then run --final once):\n")
        print(table.to_string(index=False))
        table.to_csv(out_dir / f"sweep_{a.split}.csv", index=False)
        return

    pq, fp = evaluate(engine, a.split, a.floor, a.k)
    summary = summarise(pq, fp)
    print(f"\nSplit: {a.split} | floor {a.floor} | k {a.k}\n")
    print(summary.to_string())
    hybrid = pq[pq.system == "hybrid (ours)"].groupby("category")[["Hit@5", "P@5", "R@20"]].mean().round(2)
    print("\nHybrid per category:\n")
    print(hybrid.to_string())
    pq.to_csv(out_dir / f"per_query_{a.split}.csv", index=False)
    summary.to_csv(out_dir / f"summary_{a.split}.csv")
    print(f"\nSaved CSVs to {out_dir}/")


if __name__ == "__main__":
    main()
