"""Entity table styling and lazy, full-document PDF navigation for Doculens."""
from hashlib import sha256

import pymupdf

SUMMARY_COLOR = (0.42, 0.72, 0.96)  # translucent blue; yellow remains search/entity evidence

MATCH_STYLE = 'background-color: #F7E3DF; color: #23334F; font-weight: 600;'


def matching_pairs(result, label, all_label, text_label):
    """Use actual returned values, not the raw query (which may be semantic)."""
    pairs = set(map(tuple, result.get('filter_pairs', ())))
    if label != text_label:
        if label == all_label:
            pairs.update(map(tuple, result.get('matched_pairs', ())))
        else:
            pairs.update((label, value) for value in result.get('matched', ()))
    return pairs


def matched_table(frame, pairs, label_names):
    """Style only matching Value cells, respecting category as well as text."""
    displayed = {(label_names.get(label, label), value) for label, value in pairs}
    def styles(row):
        return [MATCH_STYLE if col == 'Value' and (row['Label'], row['Value']) in displayed else ''
                for col in row.index]
    if frame.empty or not displayed:
        return frame
    return frame.style.apply(styles, axis=1)


def _rectangles(page, terms):
    rects = []
    for term in dict.fromkeys(terms):
        if term and term.strip():
            rects.extend(page.search_for(term))
    return rects


def text_match_pages(pdf_path, terms):
    """Find all matched page numbers; do not render any page images."""
    with pymupdf.open(pdf_path) as doc:
        return tuple(i for i, page in enumerate(doc, 1) if _rectangles(page, terms))



def verified_preview_pages(pdf, terms, candidate_pages):
    """Separate actual visible highlights from evidence-only navigation hints.

    Inspect only shortlisted evidence/entity pages; no image rendering here.
    Existing offset annotations are checked on the annotated PDF itself.
    """
    doc = (pymupdf.open(stream=pdf, filetype='pdf') if isinstance(pdf, bytes)
           else pymupdf.open(str(pdf)))
    with doc:
        candidates = sorted({int(p) for p in candidate_pages if 1 <= int(p) <= len(doc)})
        matches = []
        for number in candidates:
            page = doc[number - 1]
            annotated = any(a.type[0] == pymupdf.PDF_ANNOT_HIGHLIGHT for a in (page.annots() or ()))
            if annotated or _rectangles(page, terms):
                matches.append(number)
        return tuple(matches), tuple(p for p in candidates if p not in matches)

def annotate_summary(doc, summary):
    """Apply preview-only blue highlights at verified sentence offsets.

    summary contains the selected sentences and their original SQLite page texts.
    Never guess a location when text/coordinates differ. Return successful counts
    per page and explicit failures; only successful pages receive a Summary label.
    Existing annotations are not modified. At most five sentences are expected.
    """
    if not summary:
        return {}, []
    from highlighting import build_character_map, get_entity_quads
    by_page = {}
    for sentence in summary['sentences']:
        by_page.setdefault(sentence['page'], []).append(sentence)
    counts, failures = {}, []
    for number, sentences in by_page.items():
        try:
            if not 1 <= number <= len(doc):
                raise ValueError('Page outside PDF')
            page = doc[number - 1]
            text = summary['page_texts'][number]
            character_map = build_character_map(page, text)
        except Exception as exc:
            failures.extend((number, str(exc)) for _ in sentences)
            continue
        for sentence in sentences:
            try:
                start, end = sentence['start'], sentence['end']
                if not 0 <= start < end <= len(text) or text[start:end] != sentence['text']:
                    raise ValueError('Summary offsets do not match stored text')
                quads = get_entity_quads(character_map, start, end)
                if not quads:
                    raise ValueError('No highlight coordinates found')
                annot = page.add_highlight_annot(quads)
                annot.set_colors(stroke=SUMMARY_COLOR)
                annot.set_opacity(0.45)
                annot.set_info(content='Extractive summary: ' + sentence['text'])
                annot.update()
                counts[number] = counts.get(number, 0) + 1
            except Exception as exc:
                failures.append((number, str(exc)))
    return counts, failures


def render_page(doc, number, terms=(), dpi=110):
    """Render one page, optionally adding transient literal-text highlights."""
    if not 1 <= number <= len(doc):
        raise ValueError('Page number outside PDF')
    page = doc[number - 1]
    hits = _rectangles(page, terms)
    for rect in hits:
        page.add_highlight_annot(rect)
    return page.get_pixmap(dpi=dpi).tobytes('png'), len(hits)


def viewer_key(*parts):
    return sha256(repr(parts).encode('utf-8')).hexdigest()[:20]


def show_pdf(pdf, *, key, match_pages=(), evidence_pages=(), terms=(), dpi=110, summary=None):
    """Native page selector with Previous/Next; open one PDF and render one page.

    pdf is a path or the annotated PDF bytes from the existing offset highlighter.
    The selector starts at the first summary page when enabled, otherwise the first match; every page remains available.
    """
    import streamlit as st
    doc = (pymupdf.open(stream=pdf, filetype='pdf') if isinstance(pdf, bytes)
           else pymupdf.open(str(pdf)))
    with doc:
        count = len(doc)
        if count == 0:
            st.info('This PDF has no pages.')
            return
        matches = sorted({int(p) for p in match_pages if 1 <= int(p) <= count})
        match_set = set(matches)
        evidence_set = {int(p) for p in evidence_pages if 1 <= int(p) <= count} - match_set
        summary_counts, failures = annotate_summary(doc, summary)
        summary_set = set(summary_counts)
        # Separate navigation state for the summary overlay: first visit lands on
        # its first source page; switching it off restores the normal search view.
        if summary:
            key = viewer_key(key, 'summary', tuple((s['page'], s['start'], s['end']) for s in summary['sentences']))
        state_key = f'{key}_page'
        default = min(summary_set) if summary_set else matches[0] if matches else min(evidence_set, default=1)
        if st.session_state.get(state_key) not in range(1, count + 1):
            st.session_state[state_key] = default

        def move(delta):
            st.session_state[state_key] = max(1, min(count, st.session_state[state_key] + delta))

        def page_label(p):
            labels = []
            if p in match_set:
                labels.append('Match')
            elif p in evidence_set:
                labels.append('Evidence')
            if p in summary_set:
                labels.append('Summary')
            return f'Page {p} of {count}' + ''.join(f' · {label}' for label in labels)

        prev, selector, nxt = st.columns([1, 3, 1], vertical_alignment='bottom')
        page = selector.selectbox('Page number', list(range(1, count + 1)), key=state_key,
                                  format_func=page_label)
        prev.button('Previous', key=f'{key}_prev', disabled=page == 1,
                    on_click=move, args=(-1,), width='stretch')
        nxt.button('Next', key=f'{key}_next', disabled=page == count,
                   on_click=move, args=(1,), width='stretch')
        if matches:
            st.caption('Matched pages: ' + ', '.join(map(str, matches)))
        if evidence_set:
            st.caption('Evidence pages (no locatable search highlight): ' + ', '.join(map(str, sorted(evidence_set))))
        if summary_set:
            st.caption('Summary pages (blue): ' + ', '.join(map(str, sorted(summary_set))))
            st.caption('Blue = extractive summary · Yellow = search or extracted entities (where shown). Summary overlays are preview-only.')
        if failures:
            st.warning(f'{len(failures)} summary sentence(s) could not be located at verified PDF offsets on page(s) '
                       + ', '.join(map(str, sorted({p for p, _ in failures})))
                       + '. Their extracted text remains available in Contract Insights.')
        image, hits = render_page(doc, page, terms, dpi)
        caption = f'Page {page} of {count}'
        if page in match_set:
            caption += ' · Matched page'
        elif page in evidence_set:
            caption += ' · Supporting evidence; no locatable search highlight'
        if page in summary_set:
            caption += f' · {summary_counts[page]} summary sentence(s) highlighted'
        if terms and hits:
            caption += f' · {hits} text highlight(s)'
        st.image(image, caption=caption)
