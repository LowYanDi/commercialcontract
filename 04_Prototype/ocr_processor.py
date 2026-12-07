"""OCR fallback for scanned commercial contracts."""

import pymupdf
from pathlib import Path
import document_processor

def prepare_searchable_pdf(
    pdf_path,
    output_path,
    dpi=300,
    language="eng",
    tessdata=None
):

    pdf_path = Path(pdf_path)
    output_path = Path(output_path)

    if pdf_path.resolve() == output_path.resolve():
        raise ValueError(
            "OCR output must not overwrite the original PDF"
        )

    with pymupdf.open(pdf_path) as source:

        ocr_pages = [
            i + 1
            for i, page in enumerate(source)
            if not page.get_text("text").strip()
        ]

        # No OCR required
        if not ocr_pages:
            return pdf_path, []

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with pymupdf.open() as searchable:

            for i, page in enumerate(source):

                if i + 1 not in ocr_pages:

                    searchable.insert_pdf(
                        source,
                        from_page=i,
                        to_page=i
                    )

                else:

                    pix = page.get_pixmap(
                        dpi=dpi,
                        colorspace=pymupdf.csRGB,
                        alpha=False,
                        annots=False
                    )

                    ocr_bytes = pix.pdfocr_tobytes(
                        language=language,
                        tessdata=tessdata
                    )

                    with pymupdf.open(
                        "pdf", ocr_bytes
                    ) as ocr_pdf:

                        searchable.insert_pdf(ocr_pdf)

            searchable.save(
                output_path,
                garbage=4,
                deflate=True
            )

    return output_path, ocr_pages


def process_document_with_ocr(
    document_id,
    pdf_path,
    ocr_output_path,
    split="uploaded",
    chunk_size=120,
    overlap=30,
    dpi=300,
    language="eng",
    tessdata=None
):

    pdf_path = Path(pdf_path)

    processing_path, ocr_pages = prepare_searchable_pdf(
        pdf_path=pdf_path,
        output_path=ocr_output_path,
        dpi=dpi,
        language=language,
        tessdata=tessdata
    )

    document, chunks = document_processor.process_document(
        document_id=document_id,
        pdf_path=processing_path,
        split=split,
        chunk_size=chunk_size,
        overlap=overlap
    )

    document["filename"] = pdf_path.name

    document["source_pdf_path"] = str(pdf_path)
    document["processing_pdf_path"] = str(processing_path)

    document["ocr_applied"] = bool(ocr_pages)
    document["ocr_pages"] = ocr_pages

    document["ocr_empty_pages"] = [
        page["page_number"]
        for page in document["pages"]
        if page["page_number"] in ocr_pages
        and not page["text"].strip()
    ]

    return document, chunks


