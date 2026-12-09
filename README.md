# Doculens — Intelligent Commercial Contract & Agreement Management System

*See beyond the text. Discover what matters.*

**BMDS2123 Natural Language Processing (202609)**  
Tunku Abdul Rahman University of Management and Technology (TAR UMT)  
Tutorial Group 3

## 1. Project Overview

Doculens is an intelligent document management system that applies Natural Language Processing (NLP) techniques to automate commercial contract processing, contractual entity extraction, intelligent retrieval and extractive summarisation.

The system integrates a contract-specific Hybrid GLiNER pipeline, semantic similarity, BM25 lexical ranking, TextRank summarisation and character offset-based PDF highlighting within a Streamlit web application.

**Live Application:**  
https://commercialcontrast-xnmfhumaiuvqvnal5w4vtj.streamlit.app/

## 2. Key Features

- **Overview:** Live database statistics, entity distribution and recently uploaded contracts.
- **Smart Search:** Natural language contract retrieval combining entity matching, keyword relevance and optional semantic reranking.
- **Advanced Search:** Exact entity matching, semantic fallback, cross-category search, full-text retrieval and multi-entity filtering.
- **Upload Contract:** Automated PDF text extraction, OCR fallback, NER, duplicate detection and database storage.
- **Contract Library:** Document browsing, filtering, PDF preview, downloading and password-protected deletion of uploaded contracts.
- **Contract Insights:** TextRank extractive summarisation with source page references.
- **Explainable Ranking:** Weighted relevance score breakdown and supporting textual evidence.
- **PDF Highlighting:** Entity, keyword and summary sentence highlighting with full-document page navigation.

## 3. Dataset

The project uses the [Contract Understanding Atticus Dataset (CUAD) v1](https://www.atticusprojectai.org/cuad), introduced by Hendrycks et al. (2021) and licensed under CC BY 4.0.

| Dataset metric | Value |
|---|---:|
| Original contracts | 510 |
| Retained unique contracts | 509 |
| Development contracts | 407 |
| Evaluation contracts | 102 |
| PDF pages | 9,344 |
| Generated text chunks | 46,443 |
| Extracted NER entities | 2,416 |

The system extracts four essential contractual entity categories:

- AGREEMENT_TYPE
- CONTRACT_PARTY
- AGREEMENT_DATE
- JURISDICTION

## 4. Technologies

| Component | Technology |
|---|---|
| Programming language | Python |
| PDF processing | PyMuPDF |
| OCR | Tesseract |
| Named Entity Recognition | Hybrid GLiNER |
| Semantic embeddings | all-MiniLM-L6-v2 |
| Lexical retrieval | BM25 and IDF-weighted term coverage |
| Extractive summarisation | TextRank with TF-IDF |
| Database | SQLite |
| Web application | Streamlit |
| Cloud deployment | Streamlit Community Cloud |

## 5. Repository Structure

```text
01_Dataset/
    CUAD contracts and dataset resources
    Processed dataset manifest

03_Notebooks/
    Dataset exploration and preparation
    Document processing
    NER development and evaluation
    Semantic retrieval evaluation

04_Prototype/
    app.py
    doculens_ui.py
    document_processor.py
    ocr_processor.py
    ner.py
    database.py
    ingest.py
    search.py
    refined_search.py
    smart_search.py
    contract_insights.py
    highlighting.py
    document_viewer.py
    management.py
    evaluate_retrieval.py
    test_*.py
    contracts.db
    requirements.txt
    requirements-full.txt
    assets/

05_Documentation/
    Evaluation results and supporting figures

.streamlit/
    config.toml

packages.txt
README.md
```

## 6. Installation and Local Execution

Python 3.11 is recommended.

Install the required Python dependencies:

```bash
pip install -r 04_Prototype/requirements.txt
```

Install Tesseract OCR separately if scanned PDF processing is required. On Ubuntu or Debian:

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-eng
```

Run the Streamlit application from the repository root:

```bash
streamlit run 04_Prototype/app.py
```

An internet connection is required when downloading the pretrained MiniLM and GLiNER models for the first time.

To enable password-protected document deletion, configure the `DMS_DELETE_PASSWORD` environment variable or corresponding Streamlit secret. Original CUAD contracts cannot be deleted through the application.

The prebuilt SQLite database is included, allowing users to explore the existing contract collection without rebuilding the dataset.

### Windows Extraction Note

The CUAD dataset contains long original filenames that may exceed Windows' default path length restriction when extracted into deeply nested directories.

Extract the source code ZIP into a short directory, such as `C:\Doculens\`, preferably using 7-Zip. Alternatively, extract the archive in a Linux environment or Google Colab.

Do not rename the original dataset files, as their paths are referenced by the dataset manifest and SQLite database.

## 7. Streamlit Cloud Deployment

The application is deployed using Streamlit Community Cloud.

| Configuration | Value |
|---|---|
| Repository | lowyandi/commercialcontrast |
| Deployment branch | doculens-redesign |
| Main application file | 04_Prototype/app.py |
| Python version | 3.11 |
| Python dependencies | requirements.txt |
| System dependencies | packages.txt |

The main branch contains the final submission implementation, while the doculens-redesign branch is retained for the existing live deployment.

## 8. Database Reconstruction

The prebuilt database can be reconstructed using:

```bash
python 04_Prototype/database.py --root . \
    --ner 01_Dataset/processed/extracted_entities.jsonl \
    --pages 01_Dataset/processed/documents.jsonl \
    --out 04_Prototype/contracts.db
```

### Reproducing the Development Workflow

The original CUAD plain-text files and large intermediate JSON Lines files are excluded from this repository to reduce the submission size.

To reproduce the complete development workflow, download CUAD v1 from its official dataset website, restore the `full_contract_txt` directory under `01_Dataset/raw/CUAD_v1/`, and update the Google Drive paths in the notebooks to match the local project environment.

These additional files are not required to run the submitted Streamlit prototype using the included SQLite database.

Reconstruction is not required for normal prototype operation.

## 9. Evaluation Results

| Evaluation metric | Result |
|---|---:|
| Document processing success | 509/509 |
| Held-out NER Macro Strict F1 | 0.7436 |
| Held-out NER Macro Relaxed F1 | 0.8147 |
| Hybrid retrieval Hit@5 | 0.88 |
| Hybrid retrieval MRR | 0.85 |
| Targeted Smart Search queries at rank 1 | 7/7 |
| Verified summary sentence source matches | 20/20 |
| Automatic OCR fallback tests | 3/3 |

NER and Advanced Search benchmark results correspond to the evaluated pipeline before the final contract party filtering refinement.

Smart Search, extractive summarisation and OCR results represent targeted experimental and functional verification rather than comprehensive independent performance benchmarks.

### Retrieval Evaluation

```bash
python 04_Prototype/evaluate_retrieval.py \
    --db 04_Prototype/contracts.db \
    --split development \
    --source ner_model \
    --sweep
```

The held-out evaluation split requires the `--final` flag.

### Regression Testing

Example backend regression tests:

```bash
cd 04_Prototype

python test_refinements.py
python test_doculens.py
python test_smart_search.py
python test_search_polish.py
python test_contract_insights.py
python test_summary_highlights.py
```

## 10. System Limitations

- The NER pipeline focuses on four contractual entity categories.
- Performance depends on PDF text quality, OCR recognition and entity extraction accuracy.
- Extractive summaries may omit legally significant clauses.
- Streamlit Community Cloud does not guarantee permanent persistence of uploaded documents or database modifications.
- The prototype is intended to assist contract discovery and review, not replace professional legal assessment.

## 11. Project Contributors

- Goh Yi Jun
- Low Yan Di
- Woon Ming Han

Developed as part of the BMDS2123 Natural Language Processing group assignment at TAR UMT.

## 12. Dataset Attribution

Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.

https://arxiv.org/abs/2103.06268
