# Intelligent Commercial Contract & Agreement Management System

BMDS2123 Natural Language Processing (202609), TAR UMT, Group 3.

A document management system for commercial contracts. It extracts key entities from contract PDFs
(agreement type, contract parties, agreement date, governing-law jurisdiction) with NER, stores them in
SQLite, and lets a user search by entity. If no contract matches exactly, semantic similarity finds
related contracts. Results are shown with the matched entities highlighted in the original PDF.

Dataset: [CUAD v1](https://www.atticusprojectai.org/cuad), Contract Understanding Atticus Dataset
(Hendrycks et al., 2021), licensed CC BY 4.0. 509 unique contracts, split into 407 development and
102 evaluation documents.

## Repository structure

```
01_Dataset/            CUAD PDFs, master_clauses.csv and the processed manifest
03_Notebooks/          dataset preparation, document processing, NER, search notebooks
04_Prototype/
    app.py             Streamlit interface (search tab and upload tab)
    ingest.py          upload pipeline: PDF -> text/OCR -> NER -> database
    database.py        SQLite schema and loaders (manifest, NER entities, page text)
    search.py          exact entity search with semantic fallback
    evaluate_retrieval.py   retrieval evaluation
    ner.py, document_processor.py, highlighting.py, ocr_processor.py
    contracts.db       the built SQLite database
    requirements.txt, requirements-full.txt
05_Documentation/      evaluation results (CSV) and NER charts
```

## Run the app locally

```
pip install -r 04_Prototype/requirements-full.txt
streamlit run 04_Prototype/app.py
```

The app has two tabs:

* **Search contracts**: exact entity search, semantic fallback, highlighted PDF pages.
* **Upload a contract**: adds a new PDF (text extraction, OCR for scanned pages, NER, database). This tab needs
  the NER model (`gliner`, `torch`, installed by `requirements-full.txt`); Tesseract is needed only for scans.

The first semantic search downloads the `all-MiniLM-L6-v2` model, and the first upload downloads the GLiNER model,
so an internet connection is needed.

## Deploy on Streamlit Community Cloud (search only)

Create the app from this repository with main file `04_Prototype/app.py`. Streamlit installs
`04_Prototype/requirements.txt` (search and highlighting only). Uploading is hidden there because the NER model is
too large for the free plan; the Upload tab explains this.

## Rebuild the database

```
python 04_Prototype/database.py --root . \
    --ner 01_Dataset/processed/extracted_entities.jsonl \
    --pages 01_Dataset/processed/documents.jsonl \
    --out 04_Prototype/contracts.db
```

The two `.jsonl` files are large working files and are not stored in this repository.

## Retrieval evaluation

```
python 04_Prototype/evaluate_retrieval.py --db 04_Prototype/contracts.db --split development --source ner_model --sweep
```

The evaluation split is held out and needs the `--final` flag.
