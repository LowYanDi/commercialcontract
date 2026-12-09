"""Presentation layer for Doculens. No NLP models or storage dependencies."""
from pathlib import Path
from html import escape
import streamlit as st

ASSETS = Path(__file__).resolve().parent / 'assets'
INK = '#23334F'
CORAL = '#E58E7D'
PAGES = ('Overview', 'Smart Search', 'Advanced Search', 'Upload Contract', 'Contract Library')
LEGACY_PAGES = {'Dashboard': 'Overview', 'Search contracts': 'Advanced Search',
                'Upload a contract': 'Upload Contract', 'Manage contracts': 'Contract Library'}
PAGE_COPY = {
    'Overview': ('Document intelligence', 'See beyond the text. Discover what matters.'),
    'Smart Search': ('Smart contract search', 'Describe the agreement you need in natural language and explore the supporting evidence.'),
    'Advanced Search': ('Discover contracts', 'Search extracted entities, explore similar values or find phrases across your documents.'),
    'Upload Contract': ('Upload a contract', 'Extract, recognise and organise information from digital and scanned PDFs.'),
    'Contract Library': ('Contract library', 'Browse the collection, inspect extracted entities and manage uploaded documents.'),
}
ICONS = {'Overview': 'dashboard', 'Smart Search': 'auto_awesome', 'Advanced Search': 'search',
         'Upload Contract': 'upload_file', 'Contract Library': 'folder_open'}
NAV_KEYS = {'Overview': 'overview', 'Smart Search': 'smart', 'Advanced Search': 'search',
            'Upload Contract': 'upload', 'Contract Library': 'library'}

# Native widgets retain accessibility and keyboard interaction. CSS is cosmetic;
# if a future Streamlit release changes a test ID, widgets still function.
CSS = """<style>
/* Theme tokens are also provided in config.toml for native widgets. */
:root { --doc-ink:#23334F; --doc-coral:#E58E7D; --doc-soft:#F7E3DF; }
[data-testid="stSidebar"] { background:var(--doc-ink) !important; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top:.7rem; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg { color:#CFD9E8 !important; }
.doc-brand { width:100%; max-width:235px; margin:.15rem 0 .9rem; }
.doc-brand svg { display:block; width:100%; height:auto; }
[data-testid="stSidebar"] [class*="st-key-docnav_"] button {
    display:flex; justify-content:flex-start !important; text-align:left;
    width:100%; min-height:44px; padding:.5rem .7rem;
    background:transparent !important; color:#E6EDF6 !important;
    border:1px solid transparent !important; border-left:3px solid transparent !important;
    box-shadow:none !important; border-radius:7px; font-weight:500;
}
[data-testid="stSidebar"] [class*="st-key-docnav_"] button p,
[data-testid="stSidebar"] [class*="st-key-docnav_"] button span { color:#E6EDF6 !important; }
[data-testid="stSidebar"] [class*="st-key-docnav_"] button:hover {background:#354763 !important;}
[data-testid="stSidebar"] [class*="st-key-docnav_"] button:focus-visible {outline:2px solid #E58E7D; outline-offset:2px;}
[data-testid="stSidebar"] [class*="st-key-docnav_"] button[kind="primary"],
[data-testid="stSidebar"] [class*="st-key-docnav_"] button[data-testid="stBaseButton-primary"] {
    background:#394B65 !important; border-left-color:#E58E7D !important; font-weight:650;
}
[data-testid="stSidebar"] [class*="st-key-docnav_"] button[kind="primary"] span,
[data-testid="stSidebar"] [class*="st-key-docnav_"] button[data-testid="stBaseButton-primary"] span {color:#F7F6F4 !important;}
[data-testid="stMainBlockContainer"], .block-container {padding-top:2.1rem; padding-bottom:2.5rem; max-width:1440px;}
.doc-header h1 { color:var(--doc-heading); }
.doc-header p { color:var(--doc-muted); }
.doc-surface { color:var(--doc-heading); }
[class*="st-key-doc_surface_"] {background:var(--doc-surface); border-radius:12px;}
[class*="st-key-doc_surface_"] [data-testid="stVerticalBlockBorderWrapper"] {border-radius:12px;}
.doc-eyebrow {font-size:.75rem; font-weight:650; letter-spacing:.12em; text-transform:uppercase; color:var(--doc-muted); margin:0 0 .6rem;}
.doc-sidebar-label {font-size:.71rem; color:#C5D0E0; letter-spacing:.14em; text-transform:uppercase; margin:.5rem 0 .35rem;}
.doc-sidebar-footer {color:#D6DFEB; font-size:.82rem; line-height:1.55; border-top:1px solid #53627A; margin-top:1.4rem; padding-top:1rem;}
.doc-sidebar-footer b {color:#E58E7D;}
.doc-header {margin-bottom:.65rem;}
.doc-header h1 {font-size:clamp(1.8rem,3vw,2.55rem); font-weight:720; letter-spacing:-.045em; line-height:1.12; margin:0 0 .4rem; padding:0;}
.doc-header p {font-size:.98rem; margin:0; opacity:.82;}
.doc-kpi {border:1px solid var(--doc-border); border-radius:12px; background:var(--doc-surface); color:var(--doc-heading); min-height:108px; padding:1rem 1.05rem; box-sizing:border-box;}
.doc-kpi-label {font-size:.86rem; color:var(--doc-muted); font-weight:550;}
.doc-kpi-value {font-size:2rem; font-weight:680; line-height:1.2; letter-spacing:-.035em; margin-top:.5rem;}
.doc-kpi-mark {float:right; display:flex; align-items:center; justify-content:center; width:34px; height:34px; border-radius:8px; background:#F7E3DF; color:#23334F;}
.doc-kpi-mark svg {width:18px; height:18px;}
[data-testid="stMain"] [data-testid="stBaseButton-primary"] {background:var(--doc-primary) !important; color:var(--doc-primary-text) !important; border-color:var(--doc-primary) !important;}
[data-testid="stMain"] [data-testid="stBaseButton-primary"] p {color:var(--doc-primary-text) !important;}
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
    # The native theme is the source of truth for inputs, charts and tables.
    # Custom surfaces follow the viewer's current theme rather than mixing modes.
    context_theme = getattr(st.context, 'theme', None)
    dark = getattr(context_theme, 'type', 'light') == 'dark'
    colors = ('#23334F', '#F7F6F4', '#BCC9D9', '#495A72', '#E58E7D', '#19263A') if dark else (
        '#FFFFFF', '#23334F', '#5E6C82', '#DDE0E5', '#23334F', '#FFFFFF')
    names = ('surface', 'heading', 'muted', 'border', 'primary', 'primary-text')
    tokens = ';'.join(f'--doc-{name}:{value}' for name, value in zip(names, colors))
    st.html(f'<style>:root {{{tokens};}}\n' + CSS.removeprefix("<style>"))
    old = st.session_state.get('navigation', 'Overview')
    page = old if old in PAGES else LEGACY_PAGES.get(old, 'Overview')
    st.session_state['navigation'] = page
    with st.sidebar:
        # Trusted local SVG, rendered as a vector at the browser's resolution.
        logo = (ASSETS / 'doculens-logo.svg').read_text(encoding='utf-8')
        st.markdown(f'<div class="doc-brand" role="img" aria-label="Doculens — Document intelligence">{logo}</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="doc-sidebar-label">Workspace</div>', unsafe_allow_html=True)
        for item in PAGES:
            st.button(item, key=f'docnav_{NAV_KEYS[item]}',
                      icon=f':material/{ICONS[item]}:', width='stretch',
                      type='primary' if item == page else 'secondary',
                      on_click=go_to, args=(item,))
        st.markdown('<div class="doc-sidebar-footer"><b>Didi &amp; Friends</b><br>BMDS2123 · Natural Language Processing<br>Commercial contract management</div>', unsafe_allow_html=True)
    return page


def page_header(page):
    title, sub = PAGE_COPY[page]
    st.markdown(f'<div class="doc-eyebrow">Workspace / {escape(page)}</div>'
                f'<div class="doc-header"><h1>{escape(title)}</h1><p>{escape(sub)}</p></div>',
                unsafe_allow_html=True)


def kpi(label, value, symbol):
    paths = {
        '▤': '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h5"/>',
        '⌕': '<circle cx="10.5" cy="10.5" r="6"/><path d="m15 15 5 5"/>',
        '≡': '<path d="M7 3h10l4 4v14H7zM17 3v5h4M3 7v14"/><path d="M10 12h7M10 16h7"/>',
        '↑': '<path d="M12 16V4m-5 5 5-5 5 5M4 15v5h16v-5"/>',
    }
    icon = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            + paths.get(symbol, paths['▤']) + '</svg>')
    st.markdown(f'<div class="doc-kpi"><span class="doc-kpi-mark">{icon}</span>' 
                f'<div class="doc-kpi-label">{escape(label)}</div>'
                f'<div class="doc-kpi-value">{int(value):,}</div></div>', unsafe_allow_html=True)


def pill(label):
    st.markdown(f'<span class="doc-pill">{escape(str(label))}</span>', unsafe_allow_html=True)


def recent_file(filename, metadata):
    st.markdown(f'<div class="doc-file-title">{escape(str(filename))}</div>'
                f'<div class="doc-file-meta">{escape(str(metadata))}</div>', unsafe_allow_html=True)
