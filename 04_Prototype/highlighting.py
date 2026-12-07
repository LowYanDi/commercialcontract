"""PDF entity highlighting module."""

import pymupdf
from itertools import groupby

def build_character_map(page, reference_text):

    text_page = page.get_textpage(
        flags=pymupdf.TEXTFLAGS_TEXT
    )

    extracted_text = text_page.extractTEXT()

    if extracted_text != reference_text:
        raise ValueError(
            "Current PDF text differs from stored page text."
        )

    raw_data = text_page.extractRAWDICT()

    glyphs = []
    span_id = 0

    for block in raw_data["blocks"]:

        if block["type"] != 0:
            continue

        for line in block["lines"]:

            for span in line["spans"]:

                span_id += 1

                for char in span["chars"]:

                    for c in char["c"]:

                        if not c.isspace():

                            glyphs.append((
                                c,
                                span_id,
                                line["dir"],
                                span,
                                char
                            ))

    positions = [
        i for i, c in enumerate(reference_text)
        if not c.isspace()
    ]

    expected = "".join(
        reference_text[i] for i in positions
    )

    actual = "".join(g[0] for g in glyphs)

    if expected != actual:
        raise ValueError(
            "Character coordinate alignment failed."
        )

    return dict(zip(positions, glyphs))


def get_entity_quads(
    character_map,
    start,
    end
):

    selected = [
        character_map[i]
        for i in range(start, end)
        if i in character_map
    ]

    quads = []

    for _, group in groupby(
        selected,
        key=lambda item: item[1]
    ):

        items = list(group)

        line_direction = items[0][2]
        span = items[0][3]

        characters = [
            item[4] for item in items
        ]

        quad = pymupdf.recover_span_quad(
            line_direction,
            span,
            chars=characters
        )

        quads.append(quad)

    return quads


def highlight_pdf(
    pdf_path,
    entities,
    page_texts
):

    character_maps = {}
    highlighted_count = 0
    errors = []

    with pymupdf.open(pdf_path) as doc:

        for entity in entities:

            try:

                page_number = entity["page_number"]
                start = entity["start"]
                end = entity["end"]

                if not 1 <= page_number <= len(doc):
                    raise ValueError("Invalid page number")

                page = doc[page_number - 1]

                reference_text = page_texts[page_number]

                if not 0 <= start < end <= len(reference_text):
                    raise ValueError("Invalid entity offsets")

                if reference_text[start:end] != entity["text"]:
                    raise ValueError("Entity text mismatch")

                if page_number not in character_maps:

                    character_maps[page_number] = (
                        build_character_map(
                            page,
                            reference_text
                        )
                    )

                quads = get_entity_quads(
                    character_maps[page_number],
                    start,
                    end
                )

                if not quads:
                    raise ValueError("No highlight coordinates found")

                annotation = page.add_highlight_annot(quads)

                annotation.set_info(
                    content=(
                        f'{entity["label"]}: '
                        f'{entity["text"]}'
                    )
                )

                annotation.update()

                highlighted_count += 1

            except Exception as e:

                errors.append({
                    "entity": entity,
                    "error": str(e)
                })

        pdf_bytes = doc.tobytes(
            garbage=4,
            deflate=True
        )

    return pdf_bytes, highlighted_count, errors


