"""
app.py  (Member 3: Database, Semantic Search & Interface)

Streamlit interface for the Commercial Contract DMS.

    streamlit run app.py

Settings (environment variables, optional):
    DMS_DB    path to contracts.db            (default: contracts.db next to this file)
    DMS_ROOT  project folder with 01_Dataset  (default: parent of this file's folder)

Doculens: five views with sidebar navigation, live dashboard and recent uploads.
Uploads require GLiNER and PyTorch; deletion requires DMS_DELETE_PASSWORD.

Needs: streamlit, pandas, pymupdf, sentence-transformers (see requirements.txt;
       requirements-full.txt adds gliner for uploads).
"""
import importlib.util
import hmac
import threading
from contextlib import closing
from html import escape
import os
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st

from search import LABELS, ContractSearch
from refined_search import ALL, TEXT, run_search
from management import stats, browse, delete_uploaded, original_path, recent_documents
from doculens_ui import ASSETS, INK, CORAL, go_to, navigation, page_header, kpi, pill, recent_file
from smart_search import search_contracts, words as smart_words
from contract_insights import document_summary, relevance_breakdown
from document_viewer import matching_pairs, matched_table, show_pdf, viewer_key, text_match_pages, verified_preview_pages

try:                                   # Member 1's offset-based highlighter (same folder)
    from highlighting import highlight_pdf
except ImportError:                    # app still works: falls back to text-search highlighting
    highlight_pdf = None

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DMS_ROOT", HERE.parent))
DB_PATH = os.environ.get("DMS_DB", str(HERE / "contracts.db"))

LABEL_NAMES = {
    ALL: "All entity categories",
    TEXT: "Full document text",
    "AGREEMENT_TYPE": "Agreement type",
    "CONTRACT_PARTY": "Contract party",
    "AGREEMENT_DATE": "Agreement date",
    "JURISDICTION": "Jurisdiction (governing law)",
    "EFFECTIVE_DATE": "Effective date",
    "EXPIRATION_DATE": "Expiration date",
    "RENEWAL_TERM": "Renewal term",
}
HINTS = {
    ALL: "e.g. supply agreement, Siemens, California, or 2020",
    TEXT: "e.g. confidentiality, governing law, termination notice",
    "AGREEMENT_TYPE": "e.g. supply agreement, product supply contract",
    "CONTRACT_PARTY": "e.g. a company name (e.g. Acme Corp, Siemens)",
    "AGREEMENT_DATE": "e.g. 3/15/2020, 15 March 2020 or just 2020",
    "JURISDICTION": "e.g. Nevada, Delaware, state of New York",
    "EFFECTIVE_DATE": "e.g. 2019 or 1/1/2019",
    "EXPIRATION_DATE": "e.g. 2025 or perpetual",
    "RENEWAL_TERM": "e.g. 1 year",
}

st.set_page_config(page_title="Doculens | Document Intelligence",
                   page_icon=str(ASSETS / "doculens-mark.png"), layout="wide",
                   initial_sidebar_state="expanded")


# ------------------------------------------------------------------ helpers
def find_pdf(rel_path):
    """Locate a PDF below the project folder. Tolerates Unicode normalisation (NFC/NFD) and case
    differences in file names, which differ between operating systems and zip tools."""
    p = ROOT / rel_path
    if p.exists():
        return p
    for form in ("NFC", "NFD"):
        q = ROOT / unicodedata.normalize(form, rel_path)
        if q.exists():
            return q
    folder = p.parent
    if folder.exists():
        want = unicodedata.normalize("NFC", Path(rel_path).name).casefold()
        for f in folder.iterdir():
            if unicodedata.normalize("NFC", f.name).casefold() == want:
                return f
    return p


def processing_available():
    """Uploads need the NER model (gliner + torch) and the teammates' processing modules."""
    return (all(importlib.util.find_spec(m) for m in ("gliner", "torch"))
            and (HERE / "ner.py").exists() and (HERE / "document_processor.py").exists())


# ------------------------------------------------------------------ cached helpers
@st.cache_resource(show_spinner="Opening database...")
def get_engine(db_path, source):
    return ContractSearch(db_path, source=source)


@st.cache_resource(show_spinner=False)
def mutation_lock():
    # Serialise uploads/deletions across sessions in this app process.
    return threading.RLock()


@st.cache_resource(show_spinner=False)
def get_ner():
    import ner
    return ner.get_ner_engine()


@st.cache_data(show_spinner=False, max_entries=12)
def cached_text_match_pages(pdf_path, terms, file_version):
    return text_match_pages(pdf_path, terms)


@st.cache_data(show_spinner=False, max_entries=6)
def offset_highlight(db_path, pdf_path, document_id, ents, max_pages=3, preview_pages=None):
    """Highlight entities at their exact NER offsets (page_number, start, end) with highlighting.py.
    ents: tuple of (label, page_number, start, end, is_match). Returns (pdf_bytes, n_ok, n_failed, images)."""
    with closing(sqlite3.connect(db_path)) as con:
        texts = dict(con.execute("SELECT page_number, text FROM pages WHERE document_id = ?", (document_id,)))
    entities = [{"label": l, "text": texts[p][st_:en], "page_number": p, "start": st_, "end": en}
                for l, p, st_, en, _ in ents if p in texts]       # text = the exact slice, as the module checks
    pdf_bytes, n_ok, errors = highlight_pdf(pdf_path, entities, texts)
    matched_pages = sorted({p for _, p, _, _, m in ents if m})
    other_pages = sorted({p for _, p, _, _, _ in ents} - set(matched_pages))
    focus = matched_pages + other_pages if preview_pages is None else list(preview_pages)
    images = []
    if n_ok:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            for p in focus[:max_pages]:
                images.append((p, doc[p - 1].get_pixmap(dpi=110).tobytes("png")))
    return pdf_bytes, n_ok, len(errors), images


def entity_offsets(engine, document_id, label, matched_texts, include_others, matched_pairs=(), filter_pairs=()):
    """NER entities of this document with offsets: the matched ones, optionally all the others too."""
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT label, text, page_number, start_char, end_char FROM entities "
            "WHERE document_id = ? AND source = 'ner_model' AND page_number IS NOT NULL", (document_id,)).fetchall()
    out = []
    for r in rows:
        pair = (r["label"], r["text"])
        is_match = (pair in filter_pairs or (pair in matched_pairs if label == ALL
                    else r["label"] == label and r["text"] in matched_texts))
        if is_match or include_others:
            out.append((r["label"], r["page_number"], r["start_char"], r["end_char"], is_match))
    return tuple(out)


def doc_entities(engine, document_id):
    # Read committed rows from the current database file, not a cached connection.
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT label, text, source FROM entities WHERE document_id = ? AND source = ? ORDER BY label",
            (document_id, engine.source)).fetchall()
    return pd.DataFrame([{"Label": LABEL_NAMES.get(r["label"], r["label"]), "Value": r["text"],
                          "Source": r["source"]} for r in rows], columns=["Label", "Value", "Source"])


def doc_info(engine, document_id):
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        return con.execute(
            "SELECT document_id, filename, pdf_path, n_pages, split, text_hash FROM documents WHERE document_id = ?", (document_id,)
        ).fetchone()


# ------------------------------------------------------------------ explainability and on-demand summaries
@st.cache_data(show_spinner=False, max_entries=12)
def cached_contract_summary(db_path, document_id, text_hash):
    return document_summary(db_path, document_id, text_hash)


def show_score_breakdown(result, criteria, key):
    if not st.toggle("Why this result? · Relevance score breakdown", key=key+"_explain"):
        return
    details = relevance_breakdown(result, criteria)
    with st.container(border=True):
        st.markdown("**How the relevance score is calculated**")
        rows = []
        for part in details["parts"]:
            rows.append({"Component": part["component"], "Score": f"{part['value']:.4f}",
                         "Weight": f"{part['weight']:.0%}", "Contribution": f"{part['contribution']:.4f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        calculation = " + ".join(f"{p['weight']:.2f} × {p['value']:.4f}" for p in details["parts"])
        st.markdown(f"**Relevance = {details['total']:.4f}**")
        st.caption(calculation + f" ≈ {details['total']:.4f} (displayed as {result['score']:.2f})")
        if details["criteria"]:
            st.markdown("**Weighted entity coverage**")
            st.dataframe(pd.DataFrame([{"Category": LABEL_NAMES[c["label"]], "Criterion": c["requested"],
                "Weight": c["weight"], "Status": "Matched" if c["matched"] else "Not matched"}
                for c in details["criteria"]]), hide_index=True)
            st.caption(f"Matched weight / total weight = {details['matched_weight']:g} / {details['available_weight']:g} = {result['entity_coverage']:.4f}. Each recognised criterion is counted once.")
        else:
            st.caption("No entity criteria were identified, so ranking uses content only.")
        st.caption("Keyword relevance combines best-page BM25 (60%) and IDF-weighted query-term coverage (40%).")
        if details["semantic"]:
            st.caption("Semantic similarity is clipped cosine similarity between the query and the first supporting passage (filename fallback if no passage). This result was in the top-20 reranking shortlist.")
        else:
            st.caption("Semantic reranking was not applied to this result. It may be disabled, unavailable or outside the top-20 shortlist.")
        st.caption("Manually chosen weights · heuristic relevance, not confidence or accuracy. Rounded components may not sum exactly to the displayed score.")


def show_contract_insights(document_id, context):
    # Read the current identity before rendering cached results (IDs can be reused).
    with closing(sqlite3.connect(DB_PATH)) as con:
        row = con.execute("SELECT text_hash, n_pages FROM documents WHERE document_id=?", (document_id,)).fetchone()
    if not row:
        return
    text_hash, n_pages = row
    key = "insights_" + viewer_key(context, document_id, text_hash)
    if not st.toggle("Contract Insights · Generate extractive summary", key=key):
        return
    with st.container(border=True):
        st.markdown("**Contract Insights**")
        st.caption("NER-based overview and key sentences selected from the original extracted text.")
        with closing(sqlite3.connect(DB_PATH)) as con:
            entities = con.execute("SELECT label,text FROM entities WHERE document_id=? AND source='ner_model' ORDER BY page_number, start_char", (document_id,)).fetchall()
        overview = []
        for label in ("AGREEMENT_TYPE", "CONTRACT_PARTY", "AGREEMENT_DATE", "JURISDICTION"):
            values = list(dict.fromkeys(text for category,text in entities if category == label))
            overview.append({"Field":LABEL_NAMES[label], "Value":"; ".join(values) if values else "Not recognised"})
        overview.append({"Field":"Document length", "Value":f"{n_pages} page(s)"})
        st.dataframe(pd.DataFrame(overview), hide_index=True)
        st.markdown("**Extractive summary**")
        try:
            with st.spinner("Selecting important sentences using TextRank…"):
                out = cached_contract_summary(DB_PATH, document_id, text_hash)
        except Exception as exc:
            st.warning(f"Summary unavailable ({type(exc).__name__}). The original document remains available.")
            return
        if not out["sentences"]:
            st.info("Not enough complete extracted sentences for a reliable extractive overview. Browse the original PDF instead.")
            return
        for i, sentence in enumerate(out["sentences"], 1):
            st.caption(f"{i}. Source page {sentence['page']} · Extracted text")
            st.html(f'<div style="border-left:3px solid #E58E7D;padding:.25rem .85rem;line-height:1.55;overflow-wrap:anywhere;white-space:pre-wrap">{escape(sentence["text"])}</div>')
        st.caption(f"TextRank · {out['ranked_count']} of {out['candidate_count']} unique eligible sentences ranked · {len(out['sentences'])} selected. Use the PDF page navigator to verify the source.")
        if out["ranked_count"] < out["candidate_count"]:
            st.caption("For longer contracts, the candidate pool is evenly sampled across the document before ranking.")
        st.caption("Extractive overview only. Important clauses may be omitted; PDF/OCR text and sentence boundaries may be imperfect. This is not legal advice or a comprehensive review.")
        if not st.checkbox("Highlight summary sentences in PDF", value=True, key=key+"_highlight"):
            return None
        # Use the original page text from the same document identity. Never derive
        # highlight coordinates from a paraphrase or a different uploaded version.
        numbers = sorted({s['page'] for s in out['sentences']})
        placeholders = ','.join('?' for _ in numbers)
        with closing(sqlite3.connect(DB_PATH)) as con:
            page_texts = dict(con.execute(
                f"SELECT p.page_number,p.text FROM pages p JOIN documents d ON p.document_id=d.document_id "
                f"WHERE d.document_id=? AND d.text_hash=? AND p.page_number IN ({placeholders})",
                (document_id, text_hash, *numbers)))
        st.caption("Open the PDF preview below to see the source sentences in light blue. All pages remain browsable.")
        return {"sentences": out["sentences"], "page_texts": page_texts}


# ------------------------------------------------------------------ result rendering
def render_result(engine, r, rank, label):
    info = doc_info(engine, r["document_id"])
    if info is None:
        return  # another session may have removed an uploaded contract
    tag = ("TEXT MATCH" if r["match_type"] == "text" else "EXACT" if r["match_type"] == "exact" else f"SIMILAR {r['score']:.2f}")
    title = f"{rank}. {r['document_id']}  |  {', '.join(r['matched'])}  |  {tag}"

    with st.expander(title, expanded=(rank == 1)):
        pill(tag)
        left, right = st.columns([2, 3])
        with left:
            st.markdown(f"**File:** {info['filename']}")
            st.markdown(f"**Pages:** {info['n_pages']}  |  **Split:** {info['split']}")
            st.markdown(f"**Matched value:** {', '.join(r['matched'])}")
            for matched_label, value in r.get("matched_pairs", []):
                st.text(f"{LABEL_NAMES.get(matched_label, matched_label)}: {value}")
            for matched_label, value in r.get("filter_pairs", []):
                st.text(f"Filter — {LABEL_NAMES.get(matched_label, matched_label)}: {value}")
            for page, snippet in r.get("hits", []):
                st.caption(f"Page {page}: …{snippet}…")
            pdf_file = find_pdf(info["pdf_path"])
            if pdf_file.is_file():
                if st.toggle("Prepare PDF downloads", key=f"prepare_{r['document_id']}"):
                    original = original_path(ROOT, info) if info["split"] == "uploaded" else pdf_file
                    if original.is_file():
                        st.download_button("Download original PDF", original.read_bytes(),
                                           file_name=Path(info["filename"]).name, mime="application/pdf",
                                           key=f"dl_{r['document_id']}")
                    if original != pdf_file:
                        st.download_button("Download searchable PDF", pdf_file.read_bytes(),
                                           file_name=pdf_file.name, mime="application/pdf",
                                           key=f"ocr_{r['document_id']}")
            else:
                st.warning("PDF not found in the project folder.")
        with right:
            table = doc_entities(engine, r["document_id"])
            table_pairs = matching_pairs(r, label, ALL, TEXT)
            st.dataframe(matched_table(table, table_pairs, LABEL_NAMES), hide_index=True)
            if table_pairs and not table.empty:
                st.caption("Coral cells indicate matched search or filter entities.")

        summary_preview = show_contract_insights(r["document_id"], "advanced")
        if pdf_file.is_file() and st.toggle("Show highlighted PDF pages", key=f"hl_{r['document_id']}"):
            use_offsets = label != TEXT and highlight_pdf is not None and engine.source == "ner_model"
            pairs = r.get("matched_pairs", ())
            filter_pairs = r.get("filter_pairs", ())
            ents = entity_offsets(engine, r["document_id"], label, set(r["matched"]), False, pairs, filter_pairs) if use_offsets else ()
            file_version = (pdf_file.stat().st_mtime_ns, pdf_file.stat().st_size)
            key = viewer_key("search", r["document_id"], engine.source, label, tuple(r["matched"]), tuple(filter_pairs), file_version)
            if ents:
                also = st.checkbox("Also highlight the other extracted entities", key=f"all_{r['document_id']}")
                if also:
                    ents = entity_offsets(engine, r["document_id"], label, set(r["matched"]), True, pairs, filter_pairs)
                matched_pages = sorted({p for _, p, _, _, match in ents if match})
                # Prepare annotated PDF once, without eagerly rendering any page images.
                with st.spinner("Preparing highlighted document..."):
                    pdf_bytes, n_ok, n_failed, _ = offset_highlight(
                        DB_PATH, str(pdf_file), r["document_id"], ents, preview_pages=())
                st.caption(f"Highlighted at the NER offsets: {n_ok} entity span(s)"
                           + (f", {n_failed} could not be located" if n_failed else ""))
                show_pdf(pdf_bytes, key=key, match_pages=matched_pages, summary=summary_preview)
                if n_ok:
                    st.download_button("Download highlighted PDF", pdf_bytes,
                                       file_name=f"{r['document_id']}_highlighted.pdf", mime="application/pdf",
                                       key=f"dlh_{r['document_id']}")
                else:
                    st.info("These entities could not be located in the PDF. The document is still available to browse.")
            else:  # reference entities or full-text matches may not have stored offsets
                terms = tuple(dict.fromkeys([*r["matched"], *(v for _, v in filter_pairs)]))
                with st.spinner("Locating matching pages..."):
                    pages = cached_text_match_pages(str(pdf_file), terms, file_version)
                if not pages:
                    st.info("The matched value was not found as literal text in the PDF. You can still browse all pages.")
                show_pdf(str(pdf_file), key=key, match_pages=pages, terms=terms, summary=summary_preview)



# Search form clearing and bounded result rendering (no model/cache reset).
def clear_search(kind):
    keys = ("last", "advanced_result_page") if kind == "advanced" else ("smart_last", "smart_result_page")
    for key in keys:
        st.session_state.pop(key, None)
    if kind == "advanced":
        st.session_state["advanced_query"] = ""
        for i in range(2):
            st.session_state[f"filter_value_{i}"] = ""
    else:
        st.session_state["smart_query"] = ""


def paginated_results(rows, key, page_size=10):
    """Render navigation only; never rerun retrieval on a page change."""
    count = len(rows)
    if not count:
        return []
    pages = (count + page_size - 1) // page_size
    if pages == 1:
        return list(enumerate(rows, 1))
    if st.session_state.get(key) not in range(1, pages + 1):
        st.session_state[key] = 1
    def move(delta):
        st.session_state[key] = max(1, min(pages, st.session_state[key] + delta))
    a, b, c = st.columns([1, 3, 1], vertical_alignment="bottom")
    page = b.selectbox("Results page", list(range(1, pages + 1)), key=key,
                       format_func=lambda n: f"Page {n} of {pages}")
    a.button("Previous results", key=key+"_prev", disabled=page==1, on_click=move, args=(-1,), width="stretch")
    c.button("Next results", key=key+"_next", disabled=page==pages, on_click=move, args=(1,), width="stretch")
    start = (page - 1) * page_size
    stop = min(start + page_size, count)
    st.caption(f"Showing contracts {start + 1}–{stop} of {count} selected results.")
    return list(enumerate(rows[start:stop], start + 1))

# ------------------------------------------------------------------ search tab
def search_tab():
    with closing(sqlite3.connect(DB_PATH)) as con:
        sources = [r[0] for r in con.execute("SELECT DISTINCT source FROM entities")]
    SOURCE_NAMES = {"ner_model": "NER model predictions (the system)",
                    "cuad_reference": "CUAD human labels (reference)"}
    default_source = "ner_model" if "ner_model" in sources else sources[0]
    with st.expander("Research & Evaluation Settings", expanded=False):
        st.caption("NER predictions are the default system output. CUAD human labels are provided for research comparisons only; newly uploaded contracts have no human reference labels.")
        source = st.radio("Entities searched", sources, index=sources.index(default_source), horizontal=True,
                          format_func=lambda x: SOURCE_NAMES.get(x, x), key="search_source")
    if source != default_source:
        st.caption("Research mode: searching CUAD reference annotations, not system predictions.")
    engine = get_engine(DB_PATH, source)
    available = [r[0] for r in engine.con.execute("SELECT DISTINCT label FROM entities WHERE source = ?", (source,))]
    labels = [l for l in LABELS if l in available]
    has_uploads = engine.con.execute("SELECT 1 FROM documents WHERE split = 'uploaded' LIMIT 1").fetchone()
    splits = ["all", "development", "evaluation"] + (["uploaded"] if has_uploads else [])

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 4, 2])
        label = c1.selectbox(
            "Search by",
            labels + [ALL, TEXT],
            format_func=lambda x: LABEL_NAMES[x],
            key="advanced_label",
        )
        query = c2.text_input(
            "Search query",
            placeholder=HINTS.get(label, "Enter search query..."),
            key="advanced_query",
        )
        split = c3.selectbox("Contracts", splits, key="advanced_split")
        with st.expander("Additional entity filters (optional, all must match)"):
            filters = []
            for i in range(2):
                a, b = st.columns([2, 3])
                flabel = a.selectbox(
                    f"Filter {i+1} category",
                    [None] + labels,
                    format_func=lambda x: LABEL_NAMES[x] if x else "None",
                    key=f"filter_label_{i}",
                )
                fvalue = b.text_input(
                    f"Filter {i+1} value",
                    placeholder=HINTS.get(flabel, "") if flabel else "",
                    key=f"filter_value_{i}",
                )
                if flabel and fvalue.strip():
                    filters.append((flabel, fvalue))
        result_limit = st.selectbox(
            "Maximum results to show",
            [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, "All"],
            index=2,
            key="advanced_limit",
        )
        max_docs = None if result_limit == "All" else result_limit
        a, b = st.columns(2)
        submitted = a.button("Search", type="primary", width="stretch", key="advanced_search_submit")
        b.button("Clear search", on_click=clear_search, args=("advanced",), width="stretch", key="advanced_search_clear")
    st.caption("Hints: " + "  |  ".join(f"{LABEL_NAMES[k]}: {HINTS[k]}" for k in labels))

    if submitted:
        st.session_state.pop("advanced_result_page", None)
    if submitted and query.strip():
        use_split = None if split == "all" else split
        try:
            out = run_search(engine, label, query, split=use_split, max_docs=max_docs, filters=filters)
        except Exception as exc:                         # e.g. the embedding model could not be loaded
            st.warning(f"The similarity model is not available ({type(exc).__name__}). "
                       "Showing exact matches only.")
            out = run_search(engine, label, query, split=use_split, max_docs=max_docs, filters=filters, use_semantic=False)
        st.session_state["last"] = {"label": label, "query": query, "split": split, "source": source, "out": out, "filters": filters, "version": 3}
    elif submitted:
        st.session_state.pop("last", None)
        st.warning("Please type something to search for.")

    last = st.session_state.get("last")
    if last and ("total" not in last.get("out", {}) or last.get("version") != 3):
        st.session_state.pop("last", None)
        last = None
    if last and last.get("source") == source:
        out, shown_label = last["out"], LABEL_NAMES[last["label"]]
        if last.get("filters"):
            st.caption("Additional exact filters: " + " AND ".join(f"{LABEL_NAMES[k]} = {v}" for k,v in last["filters"]))
        if out["mode"] == "TEXT":
            st.success(f"Full-text match: {out['total']} contract(s) containing '{last['query']}'. Selected {len(out['results'])} for display.")
        elif out["mode"] == "EXACT":
            st.success(f"Exact match: {out['total']} contract(s) with {shown_label.lower()} "
                       f"matching '{last['query']}'. Selected {len(out['results'])} for display.")
        elif out["mode"] == "SIMILAR":
            st.warning(f"No exact match for '{last['query']}'. Showing similar {shown_label.lower()} values:")
            columns = (["Category", "Similar value", "Similarity", "Contracts"] if last["label"] == ALL else ["Similar value", "Similarity", "Contracts"])
            st.table(pd.DataFrame(out["similar_values"], columns=columns)
                     .assign(Similarity=lambda d: d["Similarity"].round(2)))
        else:
            st.error(f"No matching {shown_label.lower()} found for '{last['query']}' with the selected filters.")

        for rank, r in paginated_results(out["results"], "advanced_result_page"):
            render_result(engine, r, rank, last["label"])


# ------------------------------------------------------------------ natural-language search
SMART_EXAMPLES = (
    ("Vaccine supply", "Find a supply agreement between SutroVax and Sutro Biopharma signed in May 2018 involving vaccine manufacturing and governed by California law."),
    ("Event sponsorship", "Find an event sponsorship agreement between Newegg and Allied Esports International signed on February 1, 2019, governed by California."),
    ("Football sponsorship", "NFL football stadium sponsorship and advertising rights for a restaurant chain"),
)


def set_smart_example(query):
    st.session_state["smart_query"] = query
    st.session_state.pop("smart_last", None)
    st.session_state.pop("smart_result_page", None)


def smart_tab():
    st.caption("A document discovery assistant, not a legal-answer chatbot. Search using names, dates, topics or a description of the contract.")
    with st.container(border=True, key="doc_surface_smart_query"):
        st.markdown("**Try an example**")
        for col, (name, example) in zip(st.columns(3), SMART_EXAMPLES):
            col.button(name, key="smart_example_"+name, width="stretch", on_click=set_smart_example, args=(example,))
        with st.form("smart_form"):
            query = st.text_area("Describe your contract", key="smart_query", max_chars=600, height=110,
                                 placeholder="e.g. Find a supply agreement signed in May 2018 involving vaccine manufacturing...")
            a,b = st.columns([2,1])
            scope = a.selectbox("Collection", ["all","development","evaluation","uploaded"], key="smart_scope",
                                format_func=lambda x: {"all":"All contracts","development":"Development","evaluation":"Evaluation","uploaded":"Uploaded contracts"}[x])
            limit = b.selectbox("Results to show", [5,10,20,"All"], key="smart_limit")
            with st.expander("Search options"):
                strict = st.checkbox("Must match all identified entities", value=False, key="smart_strict",
                                     help="Exclude contracts missing any recognised agreement type, party, agreement date or jurisdiction. Other descriptive terms are ranked, not enforced.")
                semantic = st.checkbox("Use semantic similarity", value=True, key="smart_semantic",
                                       help="Improve ranking based on the meaning of the query and supporting passages. Only the top 20 candidates are reranked using MiniLM; remaining candidates keep their original ranking.")
            a, b = st.columns(2)
            submitted = a.form_submit_button("Find contracts", type="primary", width="stretch")
            b.form_submit_button("Clear search", on_click=clear_search, args=("smart",), width="stretch")
    if submitted:
        st.session_state.pop("smart_last", None)
        st.session_state.pop("smart_result_page", None)
        if not query.strip():
            st.warning("Enter a description of the contract you want to find.")
        else:
            try:
                with st.spinner("Matching entities and contract text, then ranking relevant documents…"):
                    # Use the same cached model as Advanced Search. Do not load GLiNER for queries.
                    embed = get_engine(DB_PATH, "ner_model")._embed if semantic else None
                    out = search_contracts(DB_PATH, query, split=None if scope=="all" else scope,
                                           limit=limit, require_all=strict, embed_fn=embed)
                st.session_state["smart_last"] = {"query":query,"out":out,"scope":scope,"strict":strict,"semantic":semantic,"version":2}
            except Exception as exc:
                st.error(f"Smart Search could not complete ({type(exc).__name__}). Try a shorter query or disable semantic reranking.")
    last = st.session_state.get("smart_last")
    if not last or last.get("version") != 2:
        st.session_state.pop("smart_last", None)
        return
    out = last["out"]
    st.subheader("Search results")
    with st.chat_message("user"):
        st.html(f'<p style="overflow-wrap:anywhere;white-space:pre-wrap">{escape(last["query"])}</p>')
    if out["reason"]:
        st.info(out["reason"])
        return
    criteria = out["criteria"]
    with st.container(border=True, key="doc_surface_smart_criteria"):
        st.markdown("**Recognised search criteria**")
        if criteria:
            st.dataframe(pd.DataFrame([{"Category":LABEL_NAMES[c.label], "Query criterion":c.query_text} for c in criteria]), hide_index=True)
        else:
            st.caption("No known entity criteria identified. Ranking uses descriptive document content.")
        st.caption("Dates are interpreted as agreement dates; unrecognised terms are searched as content. Results are ranked, not guaranteed to satisfy every condition.")
        if last["strict"]:
            st.caption("Strict mode: every recognised entity criterion must match. This does not enforce all descriptive content or unknown entities.")
    if out["semantic_error"]:
        st.warning("Semantic reranking was unavailable. Showing entity and keyword ranking instead.")
    elif out["semantic_used"]:
        st.caption(f"Top {out['semantic_shortlist_count']} candidates reranked using MiniLM passage similarity. Any remaining candidates retain entity and keyword ranking; their scores are not directly comparable with reranked scores.")
    else:
        st.caption("Ranking: recognised entity coverage + keyword relevance.")
    if not out["results"]:
        st.info("No relevant contracts found with these settings. Try another description or turn off strict matching.")
        return
    st.caption(f"{out['candidate_count']} candidates found; {len(out['results'])} selected for display. Relevance scores are heuristic, not accuracy or confidence.")
    engine = get_engine(DB_PATH, "ner_model")
    for rank, r in paginated_results(out["results"], "smart_result_page"):
        smart_result(engine, r, rank, criteria, last["query"])


def smart_result(engine, r, rank, criteria, query):
    did = r["document_id"]
    # Check identity as well as ID: uploaded IDs can be reused after deletion.
    with closing(sqlite3.connect(DB_PATH)) as con:
        current = con.execute("SELECT text_hash FROM documents WHERE document_id=?", (did,)).fetchone()
    if not current or current[0] != r["text_hash"]:
        st.info(f"{did} has changed or been removed. Run the search again for current results.")
        return
    info = doc_info(engine, did)
    if info is None:
        return
    matches = r["criteria_matches"]
    summary = f"{len(matches)}/{len(criteria)} recognised criteria" if criteria else "Content match"
    key = "smart_" + viewer_key(did, r["text_hash"], query)
    with st.expander(f"{rank}. {did} · {summary} · Relevance {r['score']:.2f}", expanded=rank==1):
        st.text(info["filename"])
        st.caption(f"{info['n_pages']} page(s) · {info['split']} collection")
        a,b,c = st.columns(3)
        a.metric("Recognised criteria", f"{len(matches)}/{len(criteria)}" if criteria else "—")
        b.metric("Keyword relevance", f"{r['lexical']:.2f}")
        c.metric("Passage similarity", f"{r['semantic']:.2f}" if r['semantic'] is not None else "—")
        if criteria:
            rows=[]
            for i, crit in enumerate(criteria):
                values=list(dict.fromkeys(e["text"] for e in matches.get(i,[])))
                rows.append({"Category":LABEL_NAMES[crit.label],"Requested":crit.query_text,
                             "Stored entity match":"; ".join(values) if values else "Not matched"})
            st.dataframe(pd.DataFrame(rows),hide_index=True)
            if len(matches)<len(criteria):
                st.caption("Partial match — some recognised conditions are missing from the stored predictions.")
        show_score_breakdown(r, criteria, key)
        st.markdown("**Extracted entities**")
        table=doc_entities(engine,did)
        if not table.empty:
            st.dataframe(matched_table(table,set(map(tuple,r["matched_pairs"])),LABEL_NAMES),hide_index=True)
        else:
            st.caption("No stored NER entities; this result is based on contract content.")
        st.markdown("**Supporting passages**")
        for p, passage in r["evidence"]:
            st.caption(f"Page {p} · Extracted contract text")
            st.html(f'<p style="overflow-wrap:anywhere;line-height:1.6">{escape(passage)}</p>')
        if r["matched_terms"]:
            st.caption("Matched query words: " + ", ".join(r["matched_terms"][:15]))
        summary_preview = show_contract_insights(did, key)
        st.button("Open in Contract Library", key=key+"_library", on_click=go_to, args=("Contract Library",did))
        pdf=find_pdf(info["pdf_path"])
        if not pdf.is_file():
            st.warning("PDF not found in the project folder.")
        elif st.toggle("Browse PDF and highlighted evidence",key=key+"_preview"):
            pairs=tuple(map(tuple,r["matched_pairs"]))
            # Restrict literal keyword highlighting to distinctive matched words;
            # entity spans use the existing offsets wherever available.
            entity_words={w for _,v in pairs for w in smart_words(v)}
            keywords=tuple(t for t in r["matched_terms"] if t not in entity_words)[:6]
            # Repeated entity mentions on other pages do not have stored NER offsets.
            # Include both stored values and recognised query aliases, even when offsets worked.
            aliases=tuple(criteria[i].query_text for i in matches)
            terms=tuple(dict.fromkeys((*keywords, *(v for _,v in pairs), *aliases)))
            ents=entity_offsets(engine,did,ALL,set(),False,pairs,()) if highlight_pdf is not None else ()
            try:
                if ents:
                    pdf_bytes,n_ok,n_failed,_=offset_highlight(DB_PATH,str(pdf),did,ents,preview_pages=())
                    st.caption(f"{n_ok} entity spans annotated at stored offsets; {n_failed} unavailable. Query keywords are highlighted on the displayed page.")
                    verified, evidence = verified_preview_pages(pdf_bytes, terms, r["match_pages"])
                    show_pdf(pdf_bytes,key=key,match_pages=verified,evidence_pages=evidence,terms=terms, summary=summary_preview)
                    if n_ok:
                        st.download_button("Download entity-highlighted PDF",pdf_bytes,file_name=did+"_highlighted.pdf",mime="application/pdf",key=key+"_download")
                else:
                    verified, evidence = verified_preview_pages(str(pdf), terms, r["match_pages"])
                    show_pdf(str(pdf),key=key,match_pages=verified,evidence_pages=evidence,terms=terms, summary=summary_preview)
                st.caption("Match marks a verified highlight on a suggested page; Evidence marks supporting text without a locatable PDF highlight. Literal highlights are preview-only; downloaded entity-highlighted PDFs retain stored-offset annotations.")
            except Exception as exc:
                st.warning(f"PDF preview unavailable ({type(exc).__name__}). Open the original via Contract Library.")


# ------------------------------------------------------------------ upload tab
def upload_tab():
    st.caption("01  Select PDF   →   02  Extract text / OCR   →   03  Recognise entities   →   04  Save to library")
    if not processing_available():
        st.info("Uploading is not available in this deployment: it needs the NER model (gliner and torch) "
                "and the processing modules, which are not installed here. Search works normally. "
                "Run the app locally or in Colab (pip install -r requirements-full.txt) to upload contracts.")
        return

    with st.container(border=True):
        st.markdown("**Document selection**")
        file = st.file_uploader("Upload a commercial contract (PDF)", type=["pdf"],
                                key="contract_pdf", on_change=reset_upload_result)
        use_ocr = st.checkbox("Use OCR for pages without extractable text (needs Tesseract)", value=True)
        st.caption("Digital PDFs use direct text extraction. OCR is applied only to pages without extractable text.")
        process = st.button("Process and add to database", type="primary", disabled=file is None)
    if process:
        from ingest import ingest_pdf
        with st.status("Processing the contract...", expanded=True) as status:
            try:
                def extract(document):
                    status.write("Loading NER model if needed and extracting entities…")
                    return get_ner().extract_from_document(document)
                with mutation_lock():
                    result = ingest_pdf(DB_PATH, ROOT, file.getvalue(), file.name,
                                        extract_entities=extract,
                                        use_ocr=use_ocr, progress=status.write)
                    if result["status"] == "added":
                        refresh_document_views()
                status.update(label="Done", state="complete")
                st.session_state["upload_result"] = result
            except Exception as exc:
                status.update(label="Failed", state="error")
                st.error(f"The contract could not be processed: {exc}")
                st.session_state.pop("upload_result", None)

    result = st.session_state.get("upload_result")
    if file is None or not result:
        return
    if result["status"] == "duplicate":
        st.warning(f"This contract is already in the database as {result['document_id']}.")
        return
    with closing(sqlite3.connect(DB_PATH)) as con:
        stored = con.execute("SELECT COUNT(*) FROM entities WHERE document_id=? AND source='ner_model'",
                             (result['document_id'],)).fetchone()[0]
        exists = con.execute("SELECT 1 FROM documents WHERE document_id=?", (result['document_id'],)).fetchone()
    if not exists:
        st.warning("This uploaded record is no longer in the database.")
        return
    st.subheader("Processing results")
    predicted = len(result['entities'])
    if stored != predicted:
        st.error(f"Storage verification: {predicted} entities extracted, but {stored} stored in SQLite. "
                 "The document was saved, but entity storage needs investigation.")
    elif not stored:
        st.warning(f"Added {result['document_id']} ({result['filename']}), but no entities were extracted. "
                   "Full-text search is still available.")
    else:
        st.success(f"Added {result['document_id']} ({result['filename']}): {result['n_pages']} page(s), "
                   f"{predicted} entities extracted and {stored} verified in SQLite.")
    if result["ocr_pages"]:
        st.info(f"OCR was applied to page(s) {', '.join(map(str, result['ocr_pages']))}.")
    if result["offset_mismatches"]:
        st.warning(f"{result['offset_mismatches']} entity span(s) do not match the page text exactly.")
    st.dataframe(pd.DataFrame([{"Label": LABEL_NAMES.get(e["label"], e["label"]), "Value": e["text"],
                                "Page": e["page_number"], "Confidence": round(e.get("confidence", 0), 2)}
                               for e in result["entities"]]), hide_index=True)
    summary_preview = show_contract_insights(result["document_id"], "upload")
    pdf_file = find_pdf(result["pdf_path"])
    if pdf_file.is_file() and st.toggle("Show PDF preview", value=True, key=f"upload_preview_{result['document_id']}"):
        key = viewer_key("upload", result["document_id"], pdf_file.stat().st_mtime_ns)
        if highlight_pdf is not None and result["entities"]:
            ents = tuple((e["label"], e["page_number"], e["start"], e["end"], True) for e in result["entities"])
            pdf_bytes, n_ok, n_failed, _ = offset_highlight(DB_PATH, str(pdf_file), result["document_id"], ents, preview_pages=())
            st.caption(f"Extracted entities highlighted in the PDF ({n_ok} span(s))"
                       + (f", {n_failed} could not be located" if n_failed else ""))
            show_pdf(pdf_bytes, key=key, match_pages=tuple(e["page_number"] for e in result["entities"]), summary=summary_preview)
            if n_ok:
                st.download_button("Download highlighted PDF", pdf_bytes,
                                   file_name=f"{result['document_id']}_highlighted.pdf", mime="application/pdf")
        else:
            show_pdf(str(pdf_file), key=key, summary=summary_preview)


# ------------------------------------------------------------------ management and dashboard

def reset_upload_result():
    st.session_state.pop("upload_result", None)


def refresh_document_views():
    # Invalidate data-derived caches only; keep the NER model cached.
    for source in ("ner_model", "cuad_reference", None):
        get_engine(DB_PATH, source).clear_cache()
    offset_highlight.clear()
    cached_text_match_pages.clear()
    cached_contract_summary.clear()
    st.session_state.pop("last", None)
    st.session_state.pop("smart_last", None)


def delete_password():
    password = os.environ.get("DMS_DELETE_PASSWORD", "")
    if not password:
        try:
            password = st.secrets.get("DMS_DELETE_PASSWORD", "")
        except FileNotFoundError:
            pass
    return str(password)


def manage_tab():
    # Dashboard links are resolved before library widgets are instantiated.
    # Do not change an already-rendered widget's state during the same run.
    pending = st.session_state.pop("doculens_open_contract", None)
    if pending is not None:
        st.session_state["manage_scope"] = "all"
        st.session_state["manage_query"] = ""
        st.session_state["manage_selected"] = pending
    st.caption("Original CUAD records are protected. Only uploaded contracts can be deleted by an administrator.")
    if msg := st.session_state.pop("manage_message", None):
        st.success(msg)
    if warnings := st.session_state.pop("manage_warnings", None):
        for warning in warnings:
            st.warning(warning)
    a,b = st.columns([1,3])
    scope = a.selectbox("Collection", ["all","existing","uploaded"], format_func=lambda x: {"all":"All contracts","existing":"Original CUAD contracts","uploaded":"Uploaded contracts"}[x], key="manage_scope")
    keyword = b.text_input("Filter by document ID or filename", key="manage_query")
    rows = browse(DB_PATH, scope, keyword)
    st.caption(f"{len(rows)} contract(s)")
    if not rows:
        st.info("No contracts match the selected filters.")
        return
    st.dataframe(pd.DataFrame(rows)[["document_id","filename","split","n_pages"]].rename(columns={
        "document_id":"Document ID", "filename":"Filename", "split":"Collection", "n_pages":"Pages"}),
        hide_index=True, height=min(310, 38 + 35 * len(rows)))
    ids = {r["document_id"]: r for r in rows}
    if st.session_state.get("manage_selected") not in ids:
        st.session_state["manage_selected"] = None
    selected = st.selectbox("View contract", [None] + list(ids), format_func=lambda x: f"{x} — {ids[x]['filename']}" if x else "Select a contract", key="manage_selected")
    if not selected:
        return
    r = ids[selected]
    st.divider()
    st.subheader("Document details")
    recent_file(r['filename'], f"{selected} · {r['n_pages']} page(s)")
    pill("Uploaded" if r["split"] == "uploaded" else "Original CUAD · Protected")
    engine = get_engine(DB_PATH, "ner_model")
    entity_table = doc_entities(engine, selected)
    st.markdown(f"**Extracted entities ({len(entity_table)})**")
    if entity_table.empty:
        st.warning("No stored NER entities were found for this contract.")
    else:
        st.dataframe(entity_table, hide_index=True)
    summary_preview = show_contract_insights(selected, "library")
    pdf = find_pdf(r["pdf_path"])
    # Only read PDF bytes when a user opens the preview/download section.
    if st.toggle("Show PDF preview and download", key=f"manage_preview_{selected}"):
        original = original_path(ROOT, r) if r["split"] == "uploaded" else pdf
        if original.is_file():
            st.download_button("Download original PDF", original.read_bytes(), file_name=Path(r["filename"]).name, mime="application/pdf", key=f"manage_download_{selected}")
        if pdf.is_file():
            if original != pdf:
                st.download_button("Download searchable PDF", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf", key=f"manage_ocr_{selected}")
            show_pdf(str(pdf), key=viewer_key("library", selected, pdf.stat().st_mtime_ns), dpi=110, summary=summary_preview)
    if r["split"] != "uploaded":
        st.caption("Original dataset record — protected from deletion.")
        return
    configured = delete_password()
    if not configured:
        st.info("Deletion is disabled until an administrator configures DMS_DELETE_PASSWORD.")
        return
    with st.expander("Delete uploaded contract"):
        st.warning("This permanently removes the uploaded record, its pages, entities and PDF copies from this deployment.")
        password = st.text_input("Administrator password", type="password", key=f"delete_password_{selected}")
        confirm = st.checkbox(f"I confirm deletion of {selected}", key=f"confirm_delete_{selected}")
        if st.button("Delete contract", disabled=not confirm, key=f"delete_{selected}"):
            if not hmac.compare_digest(password.encode(), configured.encode()):
                st.error("Incorrect administrator password.")
            else:
                try:
                    with mutation_lock():
                        warnings = delete_uploaded(DB_PATH, ROOT, selected)
                        reset_upload_result()
                        refresh_document_views()
                    st.session_state["manage_message"] = f"Deleted {selected}."
                    st.session_state["manage_warnings"] = warnings
                    st.rerun()
                except Exception as exc:
                    st.error(f"Deletion could not be completed: {exc}")


def dashboard_tab():
    data = stats(DB_PATH)
    a,b,c,d = st.columns(4)
    for column, label, value, symbol in (
        (a, "Total contracts", data["total"], "▤"),
        (b, "Extracted entities", data["entities"], "⌕"),
        (c, "Indexed pages", data["pages"], "≡"),
        (d, "Uploaded contracts", data["uploaded"], "↑"),
    ):
        with column:
            kpi(label, value, symbol)
    st.caption("Live collection statistics · NER predictions exclude CUAD reference annotations.")

    with st.container(border=True, key="doc_surface_quick_actions"):
        st.markdown("**Explore your documents**")
        st.caption("Find a contract by entity, phrase or a natural-language description, or add a new agreement to the library.")

        SMART_INFO = (
            "Describe the contract in plain English (e.g. parties, dates, jurisdiction, or topic). "
            "Smart Search automatically detects criteria, searches contract text, and ranks results using keyword + MiniLM semantic similarity."
        )
        ADV_INFO = (
            "Search a specific entity category (agreement type, party, date, or jurisdiction), all categories, or full text—"
            "with exact matching, semantic fallback for similar values, and optional multi-entity filters."
        )

        a, b, c = st.columns(3)
        with a:
            st.button(
                "Smart Search",
                type="primary",
                use_container_width=True,
                on_click=go_to,
                args=("Smart Search",),
                key="overview_smart",
                help=SMART_INFO,
            )
            st.caption("What is Smart Search?", help=SMART_INFO)
        with b:
            st.button(
                "Advanced Search",
                use_container_width=True,
                on_click=go_to,
                args=("Advanced Search",),
                key="overview_search",
                help=ADV_INFO,
            )
            st.caption("What is Advanced Search?", help=ADV_INFO)
        with c:
            st.button(
                "Upload document",
                use_container_width=True,
                on_click=go_to,
                args=("Upload Contract",),
                key="overview_upload",
            )

    # Display actual successful uploads only, not arbitrary original CUAD records.
    with st.container(border=True, key="doc_surface_recent"):
        a,b = st.columns([3,1])
        a.markdown("**Recent documents**")
        b.button("View library", use_container_width=True, on_click=go_to,
                 args=("Contract Library",), key="overview_library")
        recent = recent_documents(DB_PATH)
        if not recent:
            st.info("No uploaded contracts yet. New documents will appear here after processing.")
        else:
            st.caption("Latest uploaded contracts · newest first · up to 5")
            for row in recent:
                file_col, type_col, action_col = st.columns([4,2,1])
                with file_col:
                    recent_file(row['filename'], f"{row['document_id']} · {row['n_pages']} page(s) · {row['n_entities']} entities")
                with type_col:
                    st.text(row['agreement_type'] or "Type not recognised")
                    pill("Processed" if row['n_entities'] else "No entities")
                action_col.button("Open", key=f"recent_open_{row['document_id']}",
                                  use_container_width=True, on_click=go_to,
                                  args=("Contract Library", row['document_id']))

    st.markdown("### Collection analytics")
    a,b = st.columns([1, 1.25])
    with a:
        with st.container(border=True, key="doc_surface_collections"):
            st.markdown("**Contracts by collection**")
            split_counts = dict(data['by_split'])
            frame = pd.DataFrame([("Development", split_counts.get("development", 0)),
                                  ("Evaluation", split_counts.get("evaluation", 0)),
                                  ("Uploaded", split_counts.get("uploaded", 0))], columns=["Collection","Contracts"])
            st.bar_chart(frame, x="Collection", y="Contracts", color=INK, height=230)
    with b:
        with st.container(border=True, key="doc_surface_entities"):
            st.markdown("**Extracted entities by category**")
            frame = pd.DataFrame([(LABEL_NAMES.get(k,k),v) for k,v in data["by_label"]], columns=["Category","Entities"])
            if frame.empty:
                st.info("No NER predictions available.")
            else:
                st.bar_chart(frame, x="Category", y="Entities", color=CORAL, horizontal=True, height=230)
    st.caption("Prototype storage: uploaded files and database changes are local to this deployment and may be lost on redeployment. Use test documents only.")


# ------------------------------------------------------------------ page
if not Path(DB_PATH).exists():
    st.error(f"Database not found: {DB_PATH}. Run the notebook (Part A) to create contracts.db, or set DMS_DB.")
    st.stop()

# Render only one active view, keeping model loading and PDF previews lazy.
view = navigation()
page_header(view)
if view == "Smart Search":
    smart_tab()
elif view == "Advanced Search":
    search_tab()
elif view == "Upload Contract":
    upload_tab()
elif view == "Contract Library":
    manage_tab()
else:
    dashboard_tab()
