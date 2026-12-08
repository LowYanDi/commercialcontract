"""Presentation layer for Doculens. No NLP models or storage dependencies."""
from pathlib import Path
from html import escape
import streamlit as st

ASSETS = Path(__file__).resolve().parent / 'assets'
INK = '#23334F'
CORAL = '#E58E7D'
PAGES = ('Overview', 'Advanced Search', 'Upload Contract', 'Contract Library')
LEGACY_PAGES = {'Dashboard': 'Overview', 'Search contracts': 'Advanced Search',
                'Upload a contract': 'Upload Contract', 'Manage contracts': 'Contract Library'}
PAGE_COPY = {
    'Overview': ('Document intelligence', 'See beyond the text. Discover what matters.'),
    'Advanced Search': ('Discover contracts', 'Search extracted entities, explore similar values or find phrases across your documents.'),
    'Upload Contract': ('Upload a contract', 'Extract, recognise and organise information from digital and scanned PDFs.'),
    'Contract Library': ('Contract library', 'Browse the collection, inspect extracted entities and manage uploaded documents.'),
}
ICONS = {'Overview':'▦', 'Advanced Search':'⌕', 'Upload Contract':'↑', 'Contract Library':'▤'}

# Native widgets retain accessibility and keyboard interaction. CSS is cosmetic;
# if a future Streamlit release changes a test ID, widgets still function.
CSS = """<style>
:root { --doc-ink:#23334F; --doc-coral:#E58E7D; --doc-soft:#F7E3DF; }
[data-testid="stSidebar"] { background:var(--doc-ink); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top:1.2rem; }
[data-testid="stSidebar"] [data-testid="stImage"] { margin-bottom:.5rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    width:100%; border-radius:8px; padding:.55rem .65rem;
    border-left:3px solid transparent; transition:background .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background:#394B65; border-left-color:var(--doc-coral);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#354763;}
[data-testid="stSidebar"] [role="radiogroup"] label p {font-size:.95rem;}
[data-testid="stMainBlockContainer"], .block-container { padding-top:2.5rem; padding-bottom:2.5rem; max-width:1440px; }
.doc-eyebrow {font-size:.75rem; font-weight:650; letter-spacing:.12em; text-transform:uppercase; color:#68758A; margin:0 0 .6rem;}
.doc-sidebar-label {font-size:.71rem; color:#C5D0E0; letter-spacing:.14em; text-transform:uppercase; margin:1.25rem 0 .6rem;}
.doc-sidebar-footer {color:#D6DFEB; font-size:.82rem; line-height:1.55; border-top:1px solid #53627A; margin-top:1.4rem; padding-top:1rem;}
.doc-sidebar-footer b {color:#E58E7D;}
.doc-header {margin-bottom:.65rem;}
.doc-header h1 {font-size:clamp(1.8rem,3vw,2.55rem); font-weight:720; letter-spacing:-.045em; line-height:1.12; margin:0 0 .4rem; padding:0;}
.doc-header p {font-size:.98rem; margin:0; opacity:.82;}
.doc-kpi {border:1px solid #DDE0E5; border-radius:12px; background:#FFF; color:#23334F; min-height:108px; padding:1rem 1.05rem; box-sizing:border-box;}
.doc-kpi-label {font-size:.86rem; color:#5E6C82; font-weight:550;}
.doc-kpi-value {font-size:2rem; font-weight:680; line-height:1.2; letter-spacing:-.035em; margin-top:.5rem;}
.doc-kpi-mark {float:right; border-radius:7px; padding:4px 9px; background:#F7E3DF; color:#23334F; font-weight:700;}
[data-testid="stExpander"] details {border-radius:10px;}
[data-testid="stDataFrame"] {border-radius:10px; overflow:hidden;}
[data-testid="stForm"] {border-radius:12px; padding:1.15rem;}
[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {border-radius:8px; font-weight:600;}
.doc-pill {display:inline-block; background:#F7E3DF; color:#23334F; font-size:.73rem; font-weight:650; border-radius:5px; padding:3px 8px; margin:0 .25rem .25rem 0;}
.doc-file-title {font-weight:650; overflow-wrap:anywhere; margin-bottom:0;}
.doc-file-meta {font-size:.78rem; opacity:.76;}
</style>"""


def go_to(page, document_id=None):
    """Widget callback: runs before the next script execution."""
    st.session_state['navigation'] = page
    if document_id is not None:
        st.session_state['doculens_open_contract'] = document_id


def navigation():
    st.markdown(CSS, unsafe_allow_html=True)
    # Discard/migrate older navigation labels after an in-place code update.
    old = st.session_state.get('navigation', 'Overview')
    if old not in PAGES:
        st.session_state['navigation'] = LEGACY_PAGES.get(old, 'Overview')
    with st.sidebar:
        st.image(str(ASSETS / 'doculens-logo.png'), width=205)
        st.markdown('<div class="doc-sidebar-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio('Navigation', PAGES, key='navigation', label_visibility='collapsed',
                        format_func=lambda p: f'{ICONS[p]}  {p}')
        st.markdown('<div class="doc-sidebar-footer"><b>Didi &amp; Friends</b><br>BMDS2123 · Natural Language Processing<br>Commercial contract management</div>', unsafe_allow_html=True)
    return page


def page_header(page):
    title, sub = PAGE_COPY[page]
    st.markdown(f'<div class="doc-eyebrow">Workspace / {escape(page)}</div>'
                f'<div class="doc-header"><h1>{escape(title)}</h1><p>{escape(sub)}</p></div>',
                unsafe_allow_html=True)


def kpi(label, value, symbol):
    st.markdown(f'<div class="doc-kpi"><span class="doc-kpi-mark">{escape(symbol)}</span>'
                f'<div class="doc-kpi-label">{escape(label)}</div>'
                f'<div class="doc-kpi-value">{int(value):,}</div></div>', unsafe_allow_html=True)


def pill(label):
    st.markdown(f'<span class="doc-pill">{escape(str(label))}</span>', unsafe_allow_html=True)


def recent_file(filename, metadata):
    st.markdown(f'<div class="doc-file-title">{escape(str(filename))}</div>'
                f'<div class="doc-file-meta">{escape(str(metadata))}</div>', unsafe_allow_html=True)
