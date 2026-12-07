"""
app.py  (Member 3: Database, Semantic Search & Interface)

Streamlit interface for the Commercial Contract DMS.

    streamlit run app.py

Settings (environment variables, optional):
    DMS_DB    path to contracts.db            (default: contracts.db next to this file)
    DMS_ROOT  project folder with 01_Dataset  (default: parent of this file's folder)

Two tabs:
    Search contracts    exact entity search, semantic fallback, highlighted PDF pages
    Upload a contract   add a new PDF: text extraction (OCR if needed) -> NER -> database
                        (needs gliner + torch and ner.py; hidden with a note on a search-only deployment)

Needs: streamlit, pandas, pymupdf, sentence-transformers (see requirements.txt;
       requirements-full.txt adds gliner for uploads).
"""
import importlib.util
import os
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st

from search import LABELS, ContractSearch

try:                                   # Member 1's offset-based highlighter (same folder)
    from highlighting import highlight_pdf
except ImportError:                    # app still works: falls back to text-search highlighting
    highlight_pdf = None

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DMS_ROOT", HERE.parent))
DB_PATH = os.environ.get("DMS_DB", str(HERE / "contracts.db"))

LABEL_NAMES = {
    "AGREEMENT_TYPE": "Agreement type",
    "CONTRACT_PARTY": "Contract party",
    "AGREEMENT_DATE": "Agreement date",
    "JURISDICTION": "Jurisdiction (governing law)",
    "EFFECTIVE_DATE": "Effective date",
    "EXPIRATION_DATE": "Expiration date",
    "RENEWAL_TERM": "Renewal term",
}
HINTS = {
    "AGREEMENT_TYPE": "e.g. supply agreement, product supply contract",
    "CONTRACT_PARTY": "e.g. a company name",
    "AGREEMENT_DATE": "e.g. 3/15/2020, 15 March 2020 or just 2020",
    "JURISDICTION": "e.g. Nevada, state of New York",
    "EFFECTIVE_DATE": "e.g. 2019 or 1/1/2019",
    "EXPIRATION_DATE": "e.g. 2025 or perpetual",
    "RENEWAL_TERM": "e.g. 1 year",
}

st.set_page_config(page_title="Contract DMS", page_icon="📄", layout="wide")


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


@st.cache_resource(show_spinner="Loading the NER model (first use only, this can take a few minutes)...")
def get_ner():
    import ner
    return ner.get_ner_engine()


@st.cache_data(show_spinner=False, max_entries=64)
def highlight_pages(pdf_path, terms, max_pages=3):
    """Render PDF pages that contain any of `terms`, with the matches highlighted.
    Returns [(page_number, png_bytes, n_hits), ...]."""
    import pymupdf
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            hits = []
            for term in terms:
                if len(term) >= 3:
                    hits += page.search_for(term)
            if hits:
                for rect in hits:
                    page.add_highlight_annot(rect)
                pages.append((number, page.get_pixmap(dpi=110).tobytes("png"), len(hits)))
                if len(pages) >= max_pages:
                    break
    return pages


@st.cache_data(show_spinner=False, max_entries=24)
def offset_highlight(db_path, pdf_path, document_id, ents, max_pages=3):
    """Highlight entities at their exact NER offsets (page_number, start, end) with highlighting.py.
    ents: tuple of (label, page_number, start, end, is_match). Returns (pdf_bytes, n_ok, n_failed, images)."""
    con = get_engine(db_path, None).con
    texts = {p: t for p, t in con.execute("SELECT page_number, text FROM pages WHERE document_id = ?",
                                          (document_id,))}
    entities = [{"label": l, "text": texts[p][st_:en], "page_number": p, "start": st_, "end": en}
                for l, p, st_, en, _ in ents if p in texts]       # text = the exact slice, as the module checks
    pdf_bytes, n_ok, errors = highlight_pdf(pdf_path, entities, texts)
    focus = sorted({p for _, p, _, _, m in ents if m}) or sorted({p for _, p, _, _, _ in ents})
    images = []
    if n_ok:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            for p in focus[:max_pages]:
                images.append((p, doc[p - 1].get_pixmap(dpi=110).tobytes("png")))
    return pdf_bytes, n_ok, len(errors), images


def entity_offsets(engine, document_id, label, matched_texts, include_others):
    """NER entities of this document with offsets: the matched ones, optionally all the others too."""
    rows = engine.con.execute(
        "SELECT label, text, page_number, start_char, end_char FROM entities "
        "WHERE document_id = ? AND source = 'ner_model' AND page_number IS NOT NULL", (document_id,)).fetchall()
    out = []
    for r in rows:
        is_match = r["label"] == label and r["text"] in matched_texts
        if is_match or include_others:
            out.append((r["label"], r["page_number"], r["start_char"], r["end_char"], is_match))
    return tuple(out)


def doc_entities(engine, document_id):
    rows = engine.con.execute(
        "SELECT label, text, source FROM entities WHERE document_id = ? AND source = ? ORDER BY label",
        (document_id, engine.source)).fetchall()
    return pd.DataFrame([{"Label": LABEL_NAMES.get(r["label"], r["label"]), "Value": r["text"],
                          "Source": r["source"]} for r in rows])


def doc_info(engine, document_id):
    return engine.con.execute(
        "SELECT filename, pdf_path, n_pages, split FROM documents WHERE document_id = ?", (document_id,)
    ).fetchone()


# ------------------------------------------------------------------ result rendering
def render_result(engine, r, rank, label):
    info = doc_info(engine, r["document_id"])
    tag = "EXACT" if r["match_type"] == "exact" else f"SIMILAR {r['score']:.2f}"
    title = f"{rank}. {r['document_id']}  |  {', '.join(r['matched'])}  |  {tag}"

    with st.expander(title, expanded=(rank == 1)):
        left, right = st.columns([2, 3])
        with left:
            st.markdown(f"**File:** {info['filename']}")
            st.markdown(f"**Pages:** {info['n_pages']}  |  **Split:** {info['split']}")
            st.markdown(f"**Matched value:** {', '.join(r['matched'])}")
            pdf_file = find_pdf(info["pdf_path"])
            if pdf_file.exists():
                st.download_button("Download original PDF", pdf_file.read_bytes(),
                                   file_name=pdf_file.name, mime="application/pdf",
                                   key=f"dl_{r['document_id']}")
            else:
                st.warning("PDF not found in the project folder.")
        with right:
            st.dataframe(doc_entities(engine, r["document_id"]), hide_index=True)

        if pdf_file.exists() and st.toggle("Show highlighted PDF pages", key=f"hl_{r['document_id']}"):
            use_offsets = highlight_pdf is not None and engine.source == "ner_model"
            ents = entity_offsets(engine, r["document_id"], label, set(r["matched"]), False) if use_offsets else ()
            if ents:
                also = st.checkbox("Also highlight the other extracted entities", key=f"all_{r['document_id']}")
                if also:
                    ents = entity_offsets(engine, r["document_id"], label, set(r["matched"]), True)
                with st.spinner("Rendering..."):
                    pdf_bytes, n_ok, n_failed, images = offset_highlight(
                        DB_PATH, str(pdf_file), r["document_id"], ents)
                st.caption(f"Highlighted at the NER offsets: {n_ok} entity span(s)"
                           + (f", {n_failed} could not be located" if n_failed else ""))
                for number, png in images:
                    st.image(png, caption=f"Page {number}")
                if n_ok:
                    st.download_button("Download highlighted PDF", pdf_bytes,
                                       file_name=f"{r['document_id']}_highlighted.pdf", mime="application/pdf",
                                       key=f"dlh_{r['document_id']}")
                else:
                    st.info("These entities could not be located in the PDF.")
            else:                                                 # reference entities have no offsets
                with st.spinner("Rendering..."):
                    pages = highlight_pages(str(pdf_file), tuple(r["matched"]))
                if not pages:
                    st.info("The matched value was not found as text in the PDF (the contract may word "
                            "or format it differently).")
                for number, png, n_hits in pages:
                    st.image(png, caption=f"Page {number}: {n_hits} highlighted match(es) (text search)")


# ------------------------------------------------------------------ search tab
def search_tab():
    sources = [r[0] for r in sqlite3.connect(DB_PATH).execute("SELECT DISTINCT source FROM entities")]
    SOURCE_NAMES = {"ner_model": "NER model predictions (the system)",
                    "cuad_reference": "CUAD human labels (reference)"}
    default_source = "ner_model" if "ner_model" in sources else sources[0]
    source = st.radio("Entities searched", sources, index=sources.index(default_source), horizontal=True,
                      format_func=lambda x: SOURCE_NAMES.get(x, x))
    engine = get_engine(DB_PATH, source)
    available = [r[0] for r in engine.con.execute("SELECT DISTINCT label FROM entities WHERE source = ?", (source,))]
    labels = [l for l in LABELS if l in available]
    has_uploads = engine.con.execute("SELECT 1 FROM documents WHERE split = 'uploaded' LIMIT 1").fetchone()
    splits = ["all", "development", "evaluation"] + (["uploaded"] if has_uploads else [])

    with st.form("search_form"):
        c1, c2, c3 = st.columns([2, 4, 2])
        label = c1.selectbox("Search by", labels, format_func=lambda x: LABEL_NAMES[x])
        query = c2.text_input("Search query", placeholder="e.g. product supply contract")
        split = c3.selectbox("Contracts", splits)
        max_docs = st.slider("Maximum results to show", 5, 50, 15, step=5)
        submitted = st.form_submit_button("Search", type="primary")
    st.caption("Hints: " + "  |  ".join(f"{LABEL_NAMES[k]}: {HINTS[k]}" for k in labels))

    if submitted and query.strip():
        use_split = None if split == "all" else split
        try:
            out = engine.search(label, query, split=use_split, max_docs=max_docs)
        except Exception as exc:                         # e.g. the embedding model could not be loaded
            st.warning(f"The similarity model is not available ({type(exc).__name__}). "
                       "Showing exact matches only.")
            out = engine.search(label, query, split=use_split, max_docs=max_docs, use_semantic=False)
        st.session_state["last"] = {"label": label, "query": query, "split": split, "source": source, "out": out}
    elif submitted:
        st.warning("Please type something to search for.")

    last = st.session_state.get("last")
    if last and last.get("source") == source:
        out, shown_label = last["out"], LABEL_NAMES[last["label"]]
        if out["mode"] == "EXACT":
            st.success(f"Exact match: {len(out['results'])} contract(s) with {shown_label.lower()} "
                       f"matching '{last['query']}'.")
        elif out["mode"] == "SIMILAR":
            st.warning(f"No exact match for '{last['query']}'. Showing similar {shown_label.lower()} values:")
            st.table(pd.DataFrame(out["similar_values"], columns=["Similar value", "Similarity", "Contracts"])
                     .assign(Similarity=lambda d: d["Similarity"].round(2)))
        else:
            st.error(f"No exact or similar {shown_label.lower()} found for '{last['query']}'.")

        for rank, r in enumerate(out["results"], start=1):
            render_result(engine, r, rank, last["label"])


# ------------------------------------------------------------------ upload tab
def upload_tab():
    st.subheader("Add a new contract")
    st.caption("The PDF is processed with the same pipeline as the CUAD contracts: text extraction "
               "(OCR for scanned pages), named entity recognition, then storage in the database.")
    if not processing_available():
        st.info("Uploading is not available in this deployment: it needs the NER model (gliner and torch) "
                "and the processing modules, which are not installed here. Search works normally. "
                "Run the app locally or in Colab (pip install -r requirements-full.txt) to upload contracts.")
        return

    file = st.file_uploader("Upload a commercial contract (PDF)", type=["pdf"])
    use_ocr = st.checkbox("Use OCR for pages without extractable text (needs Tesseract)", value=True)
    if st.button("Process and add to database", type="primary", disabled=file is None):
        from ingest import ingest_pdf
        with st.status("Processing the contract...", expanded=True) as status:
            try:
                ner_engine = get_ner()
                result = ingest_pdf(DB_PATH, ROOT, file.getvalue(), file.name,
                                    extract_entities=ner_engine.extract_from_document,
                                    use_ocr=use_ocr, progress=st.write)
                status.update(label="Done", state="complete")
                get_engine.clear()                       # new documents: reopen the search engines
                st.session_state["upload_result"] = result
            except Exception as exc:
                status.update(label="Failed", state="error")
                st.error(f"The contract could not be processed: {exc}")
                st.session_state.pop("upload_result", None)

    result = st.session_state.get("upload_result")
    if not result:
        return
    if result["status"] == "duplicate":
        st.warning(f"This contract is already in the database as {result['document_id']}.")
        return
    st.success(f"Added {result['document_id']} ({result['filename']}): {result['n_pages']} page(s), "
               f"{len(result['entities'])} entities extracted. It can now be found in the Search tab.")
    if result["ocr_pages"]:
        st.info(f"OCR was applied to page(s) {', '.join(map(str, result['ocr_pages']))}.")
    if result["offset_mismatches"]:
        st.warning(f"{result['offset_mismatches']} entity span(s) do not match the page text exactly.")
    st.dataframe(pd.DataFrame([{"Label": LABEL_NAMES.get(e["label"], e["label"]), "Value": e["text"],
                                "Page": e["page_number"], "Confidence": round(e.get("confidence", 0), 2)}
                               for e in result["entities"]]), hide_index=True)
    pdf_file = find_pdf(result["pdf_path"])
    if highlight_pdf is not None and result["entities"] and pdf_file.exists():
        ents = tuple((e["label"], e["page_number"], e["start"], e["end"], True) for e in result["entities"])
        pdf_bytes, n_ok, n_failed, images = offset_highlight(DB_PATH, str(pdf_file), result["document_id"], ents)
        st.caption(f"Extracted entities highlighted in the PDF ({n_ok} span(s))")
        for number, png in images:
            st.image(png, caption=f"Page {number}")
        if n_ok:
            st.download_button("Download highlighted PDF", pdf_bytes,
                               file_name=f"{result['document_id']}_highlighted.pdf", mime="application/pdf")


# ------------------------------------------------------------------ page
st.title("Intelligent Commercial Contract & Agreement Management System")
st.caption("Exact entity search first. If nothing matches exactly, semantic similarity finds related contracts.")

if not Path(DB_PATH).exists():
    st.error(f"Database not found: {DB_PATH}. Run the notebook (Part A) to create contracts.db, "
             "or set the DMS_DB environment variable.")
    st.stop()

tab_search, tab_upload = st.tabs(["Search contracts", "Upload a contract"])
with tab_search:
    search_tab()
with tab_upload:
    upload_tab()
