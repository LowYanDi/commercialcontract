"""
Contract-Specific Hybrid NER Module (Member 2 Deliverable)
----------------------------------------------------------
Combines zero-shot GLiNER (urchade/gliner_medium-v2.1) with structural
contract-aware chunk routing, legal pattern matching, normalization, and
page-relative character offset preservation for PDF highlighting.

Supported essential entities:
    - AGREEMENT_TYPE
    - CONTRACT_PARTY
    - AGREEMENT_DATE
    - JURISDICTION
"""

import json
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import torch
from dateutil import parser as date_parser
from gliner import GLiNER

# ---------------------------------------------------------------------------
# Patterns & Legal Domain Lexicons
# ---------------------------------------------------------------------------

LEGAL_SUFFIXES = (
    r'\b(inc\.?|incorporated|corp\.?|corporation|llc|l\.l\.c\.?|ltd\.?|limited|'
    r'lp|l\.p\.?|llp|co\.?|company|plc|s\.a\.?|b\.v\.?|gmbh|ag|pte\.?|aktiengesellschaft)\b'
)

CONTRACT_TITLE_WORDS = (
    r'(?:AGREEMENT|CONTRACT|LICENSE|LEASE|AMENDMENT|ADDENDUM|INDENTURE|'
    r'MEMORANDUM\s+OF\s+UNDERSTANDING|LETTER\s+OF\s+INTENT|TERM\s+SHEET|'
    r'CHARTER|ARRANGEMENT|DEED|PLAN|UNDERTAKING|COVENANT)'
)

# Explicit document notices are not agreement titles. Keep genuine titles such
# as "Draft Supply Agreement" and "Confidentiality Agreement" eligible.
AGREEMENT_DISCLAIMER = re.compile(
    r'\b(?:test\s+fixture|not\s+(?:an?\s+)?(?:executed|binding|signed)\s+(?:agreement|contract)|'
    r'(?:fictional|sample)\s+(?:agreement|contract)\s+for\s+(?:software\s+)?testing(?:\s+only)?|'
    r'synthetic\s+test\s+document|sample\s+document|draft\s+only|'
    r'for\s+(?:software\s+)?testing\s+only|not\s+for\s+(?:execution|signature))\b',
    re.IGNORECASE,
)


def _mask_agreement_disclaimers(text: str) -> str:
    """Mask notice spans, not entire OCR lines, preserving page offsets."""
    return AGREEMENT_DISCLAIMER.sub(
        lambda m: re.sub(r"[^\r\n]", " ", m.group()), text
    )


_TITLE_TERM = re.compile(r"\b" + CONTRACT_TITLE_WORDS + r"\b", re.I)
_TITLE_PROSE = re.compile(
    r"\b(?:for\s+convenience|for\s+cause|entered\s+into|"
    r"governed\s+by|shall|must|may|expires?|terminat(?:e|es|ed|ion)\s+"
    r"(?:of|this|the)|is\s+(?:made|dated|effective)|hereby|herein|hereunder)\b",
    re.I,
)
# Capture a specific title after “This”, not the generic “this Agreement”.
_PREAMBLE_TITLE = re.compile(
    r"\bthis\s+((?:[A-Za-z][A-Za-z0-9'’&/\-]*\s+){1,10}?"
    + CONTRACT_TITLE_WORDS + r"(?:\s+(?:AGREEMENT|CONTRACT))?)\b", re.I
)


def _valid_agreement_candidate(text: str) -> bool:
    value = re.sub(r"\s+", " ", text).strip(" \t.,;:\"'“”")
    return bool(
        _TITLE_TERM.search(value)
        and not AGREEMENT_DISCLAIMER.search(value)
        and not _TITLE_PROSE.search(value)
        and not _TITLE_TERM.fullmatch(value)
        and not re.match(r"^(?:this|the|either|each|such|said|under|exhibit|section|article|page)\b|^\d+[.)]", value, re.I)
        and 2 <= len(value.split()) <= 14
        and len(value) <= 110
    )


def _title_case_like(value: str) -> bool:
    words = re.findall(r"[A-Za-z]+", value)
    return bool(words) and sum(w[0].isupper() for w in words) / len(words) >= 0.6


PARTY_STOPWORDS = {
    "company", "corporation", "corp", "inc", "llc", "ltd", "limited", "party", "parties",
    "agreement", "contract", "licensor", "licensee", "seller", "buyer", "purchaser",
    "customer", "client", "vendor", "supplier", "distributor", "manufacturer", "consultant",
    "contractor", "franchisee", "franchisor", "lessor", "lessee", "lender", "borrower",
    "provider", "recipient", "owner", "operator", "sponsor", "affiliate", "affiliates",
    "subsidiary", "subsidiaries", "agent", "broker", "developer", "producer", "publisher",
    "employer", "employee", "director", "board of directors", "exhibit", "section", "article",
    "effective date", "agreement date", "governing law", "confidential", "redacted",
    "united states", "u.s.", "sec", "securities and exchange commission", "herein", "hereunder",
    "each", "both", "together", "collectively", "other", "state", "commonwealth", "province"
}

BAD_JURISDICTIONS = {
    "united states", "u.s.", "us", "usa", "agreement", "contract", "state", "states",
    "province", "commonwealth", "country", "law", "laws", "jurisdiction", "court", "courts",
    "conflict", "conflicts", "choice", "federal", "applicable", "governing", "section", "article"
}

GENERIC_ROLE_REGEX = re.compile(
    r'^(?:the\s+)?(?:'
    r'party\s+[a-z0-9]+|parties|'
    r'(?:new\s+)?director(?:\s+[a-z0-9]+)?|'
    r'investor(?:\s+group)?|stockholder(?:s)?|shareholder(?:s)?|'
    r'board\s+of\s+directors|committee|exchange|commission|'
    r'company|corporation|licensor|licensee|distributor|manufacturer|'
    r'supplier|vendor|customer|client|consultant|contractor|franchisee|franchisor|'
    r'seller|buyer|purchaser|provider|recipient|lessor|lessee|lender|borrower|'
    r'producer|developer|agent|sponsor|operator|owner|employer|employee|affiliate(?:s)?'
    r')$',
    re.IGNORECASE,
)

STATE_CORP_REGEX = re.compile(
    r'^(?:a\s+|an\s+)?(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+'
    r'(?:corporation|limited\s+liability\s+company|llc|company|partnership|entity|limited\s+partnership|statutory\s+trust)$',
    re.IGNORECASE,
)

STOCK_EXCHANGE_REGEX = re.compile(
    r'\b(?:stock\s+exchange|venture\s+exchange|nasdaq|nyse|amex|otcbb|otcqb|pink\s+sheets|sec|securities\s+and\s+exchange)\b',
    re.IGNORECASE,
)

PREAMBLE_STOP_CUE = re.compile(
    r'\b(?:W\s*I\s*T\s*N\s*E\s*S\s*S\s*E\s*T\s*H|R\s*E\s*C\s*I\s*T\s*A\s*L\s*S|'
    r'W\s*H\s*E\s*R\s*E\s*A\s*S|B\s*A\s*C\s*K\s*G\s*R\s*O\s*U\s*N\s*D|NOW\s*,?\s*THEREFORE)\b'
)

DATE_REGEX = re.compile(
    r'\b(?:'
    r'(?:January|February|March|April|May|June|July|August|September|October|November|December|'
    r'Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)'
    r'\s+\d{1,2}(?:st|nd|rd|th)?\s*,?\s*(?:19|20)\d{2}'
    r'|'
    r'\d{1,2}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?'
    r'(?:January|February|March|April|May|June|July|August|September|October|November|December|'
    r'Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)'
    r'\s*,?\s*(?:19|20)\d{2}'
    r'|'
    r'\d{1,2}/\d{1,2}/(?:19|20)?\d{2}'
    r')\b',
    re.IGNORECASE,
)

GOV_LAW_CUE = re.compile(
    r'\b(?:governing\s+law|governed\s+by|construed\s+(?:and\s+enforced\s+)?in\s+accordance|'
    r'laws?\s+of\s+(?:the\s+)?(?:state|commonwealth|province|republic|kingdom|district|country)|'
    r'choice\s+of\s+law|applicable\s+law)\b',
    re.IGNORECASE,
)

GOV_LAW_DIRECT = re.compile(
    r'\b(?:laws?\s+of\s+(?:the\s+)?(?:(?:State|Commonwealth|Province|Republic|Kingdom|District|Country|Grand\s+Duchy)\s+of\s+)?)'
    r'([A-Z][A-Za-z]+(?:\s+(?:of\s+)?[A-Z][A-Za-z]+){0,3})',
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Normalization & Offset Utilities
# ---------------------------------------------------------------------------

def clean_1to1(text: str) -> str:
    """Replace non-breaking spaces, newlines, and tabs 1-for-1 with spaces to preserve exact character offsets."""
    return re.sub(r'[\xa0\n\r\t]', ' ', text)


def norm_text(s: str) -> str:
    s = re.sub(r'\s+', ' ', str(s)).strip().lower()
    return re.sub(r'^[\W_]+|[\W_]+$', '', s)


def norm_party_key(s: str) -> str:
    """Aggressive normalization key for deduplication and evaluation (strips leading 'the' and legal suffixes)."""
    s = norm_text(s)
    s = re.sub(r'^the\s+', '', s)
    s = re.sub(LEGAL_SUFFIXES, '', s)
    s = re.sub(r'[^\w\s]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def norm_jurisdiction(s: str) -> str:
    s = norm_text(s)
    s = re.sub(r'\b(the\s+)?(state|commonwealth|province|republic|kingdom|laws?)\s+of\s+', '', s)
    s = re.sub(r'[^\w\s]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def norm_date(s: str) -> str:
    """Parse contract date strings into ISO format (YYYY-MM-DD)."""
    s = str(s).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return ""
    s_clean = re.sub(r'(\d+)(st|nd|rd|th)\s+day\s+of\s+', r'\1 ', s, flags=re.I)
    s_clean = re.sub(r'\s*,\s*', ', ', s_clean)
    s_clean = re.sub(r'\s+', ' ', s_clean).strip()
    if not re.search(
        r'(\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|\d{1,2}/\d{1,2}/\d{2,4}|\b(19|20)\d{2}\b)',
        s_clean,
        re.I,
    ):
        return ""
    try:
        dt = date_parser.parse(s_clean, fuzzy=True, default=datetime(1900, 1, 1))
        if dt.year > 2026:
            dt = dt.replace(year=dt.year - 100)
        if dt.year < 1950:
            return ""
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return ""


def _make_entity(ch: dict, start: int, end: int, label: str, conf: float, norm_val: Optional[str] = None) -> Optional[dict]:
    txt = ch["text"][start:end]
    l_trim = len(txt) - len(txt.lstrip(" \t\n\r\xa0\"'“”‘’(["))
    r_trim = len(txt) - len(txt.rstrip(" \t\n\r\xa0\"'“”‘’.,;:)]"))
    start += l_trim
    end -= r_trim
    if start >= end:
        return None
    clean_txt = ch["text"][start:end]
    if norm_val is None:
        if label == "AGREEMENT_DATE":
            norm_val = norm_date(clean_txt) or norm_text(clean_1to1(clean_txt))
        elif label == "JURISDICTION":
            norm_val = norm_jurisdiction(clean_1to1(clean_txt))
        else:
            norm_val = norm_text(clean_1to1(clean_txt))
    return {
        "label": label,
        "text": clean_txt,
        "normalized_text": norm_val,
        "page_number": int(ch["page_number"]),
        "start": int(ch["start_char"] + start),
        "end": int(ch["start_char"] + end),
        "confidence": round(float(conf), 4),
    }


def chunk_document_pages(
    document_record: dict,
    chunk_size_words: int = 120,
    overlap_words: int = 30,
) -> List[dict]:
    """Fallback chunker for live uploads if only page-level text is passed."""
    doc_id = document_record.get("document_id", "UPLOAD_DOC")
    chunks = []
    step = max(1, chunk_size_words - overlap_words)
    for page in document_record.get("pages", []):
        pnum = int(page["page_number"])
        text = page.get("text", "")
        tokens = list(re.finditer(r'\S+', text))
        if not tokens:
            continue
        cnum = 1
        i = 0
        while i < len(tokens):
            end_idx = min(len(tokens) - 1, i + chunk_size_words - 1)
            s_char = tokens[i].start()
            e_char = tokens[end_idx].end()
            chunks.append({
                "chunk_id": f"{doc_id}_P{pnum:04d}_C{cnum:04d}",
                "document_id": doc_id,
                "page_number": pnum,
                "chunk_number": cnum,
                "text": text[s_char:e_char],
                "start_char": s_char,
                "end_char": e_char,
            })
            if end_idx == len(tokens) - 1:
                break
            i += step
            cnum += 1
    return chunks


# ---------------------------------------------------------------------------
# Main Hybrid NER Engine
# ---------------------------------------------------------------------------

class ContractNER:
    """Contract-specific hybrid NER pipeline using GLiNER + structural routing."""

    def __init__(self, model_name: str = "urchade/gliner_medium-v2.1", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GLiNER.from_pretrained(model_name).to(self.device)

    def _infer_batch(self, texts: List[str], labels: List[str], threshold: float) -> List[List[dict]]:
        if not texts:
            return []
        if hasattr(self.model, "inference"):
            return self.model.inference(texts, labels, threshold=threshold)
        return [self.model.predict_entities(t, labels, threshold=threshold) for t in texts]

    def extract_agreement_type(self, doc_chunks: Sequence[dict]) -> List[dict]:
        head_chunks = [c for c in doc_chunks if c["page_number"] == 1 and c.get("chunk_number", 1) <= 2]
        if not head_chunks:
            head_chunks = list(doc_chunks[:2])
        candidates = []

        def add(ch, start, end, score):
            span = ch["text"][start:end]
            if _valid_agreement_candidate(span):
                ent = _make_entity(ch, start, end, "AGREEMENT_TYPE", score)
                if ent:
                    candidates.append((score, ent["page_number"], ent["start"], ent))

        for ch in head_chunks:
            raw = ch["text"]
            flat = clean_1to1(_mask_agreement_disclaimers(raw))
            # A short, standalone heading near the beginning is strong evidence.
            pos = 0
            for line in raw.splitlines(keepends=True):
                title = clean_1to1(line).strip()
                absolute = ch["start_char"] + pos
                if (absolute < 450 and _valid_agreement_candidate(title)
                        and not title.endswith('.') and _title_case_like(title)):
                    start = len(line) - len(line.lstrip())
                    add(ch, pos + start, pos + start + len(title), 0.97 if absolute < 300 else 0.91)
                pos += len(line)

            # Works even when OCR has flattened all line breaks.
            for m in _PREAMBLE_TITLE.finditer(flat):
                if ch["start_char"] + m.start() > 900:
                    continue
                title = m.group(1)
                # Require a specific descriptor, and reject sentence-like matches.
                if re.search(r"\b(?:is|was|are|were|will|shall|may|by|between|among|under|of\s+this)\b", title, re.I):
                    continue
                if not _title_case_like(title):
                    continue
                add(ch, m.start(1), m.end(1), 0.95)

        if candidates:
            return [min(candidates, key=lambda x: (-x[0], x[1], x[2]))[3]]

        # Restrict model fallback to the document header, not later clauses.
        if head_chunks:
            ch = head_chunks[0]
            flat = clean_1to1(_mask_agreement_disclaimers(ch["text"]))[:450]
            preds = self._infer_batch([flat], ["legal agreement title", "contract name"], threshold=0.35)
            for e in (preds[0] if preds else []):
                start, end = e["start"], e["end"]
                if not 0 <= start < end <= len(flat):
                    continue
                span = ch["text"][start:end]
                if _valid_agreement_candidate(span) and _title_case_like(span):
                    add(ch, start, end, float(e["score"]))
        return [min(candidates, key=lambda x: (-x[0], x[1], x[2]))[3]] if candidates else []

    def extract_parties(self, doc_chunks: Sequence[dict]) -> List[dict]:
        p1_chunks = [c for c in doc_chunks if c["page_number"] == 1]
        if not p1_chunks:
            p1_chunks = list(doc_chunks[:2])

        preamble_chunks = list(p1_chunks[:2])
        has_between = any(
            re.search(r'\b(between|among|entered\s+into|party\s+a)\b', clean_1to1(c["text"]), re.I)
            for c in preamble_chunks
        )
        if not has_between and len(p1_chunks) >= 3:
            preamble_chunks.append(p1_chunks[2])

        sliced_chunks = []
        for ch in preamble_chunks:
            flat = clean_1to1(ch["text"])
            m_stop = PREAMBLE_STOP_CUE.search(flat)
            if m_stop and m_stop.start() > 60:
                sliced_chunks.append((ch, flat[:m_stop.start()]))
                break
            else:
                sliced_chunks.append((ch, flat))

        if not sliced_chunks:
            return []

        batch_txts = [t for _, t in sliced_chunks]
        batch_preds = self._infer_batch(batch_txts, ["company", "organization", "person"], threshold=0.45)

        raw_ents = []
        for (ch, flat), preds in zip(sliced_chunks, batch_preds):
            for e in preds:
                span_clean_ws = re.sub(r'\s+', ' ', e["text"]).strip()
                before = flat[max(0, e["start"] - 45):e["start"]]
                after = flat[e["end"]:min(len(flat), e["end"] + 55)]
                before_l, after_l = before.lower(), after.lower()

                n_eval = norm_party_key(span_clean_ws)
                if len(n_eval) < 2 or n_eval in PARTY_STOPWORDS or norm_text(span_clean_ws) in PARTY_STOPWORDS:
                    continue
                if GENERIC_ROLE_REGEX.match(span_clean_ws):
                    continue

                if STATE_CORP_REGEX.match(span_clean_ws):
                    if (
                        re.match(r"^(?:a|an)\s+", span_clean_ws, re.I)
                        or re.search(r"\b(?:a|an)\s*$", before_l)
                    ):
                        continue
                if STOCK_EXCHANGE_REGEX.search(span_clean_ws):
                    continue
                if re.fullmatch(r'[A-Z0-9]{2,5}', span_clean_ws) and not re.search(LEGAL_SUFFIXES, span_clean_ws, re.I):
                    continue
                if re.search(r'(?:nasdaq|nyse|amex|otcbb|tsx|symbol|ticker)\s*:?\s*$', before_l):
                    continue
                if re.search(r'\b(a|an|the|state\s+of|laws\s+of)\s*$', before_l) and re.search(
                    r'^\s*(corporation|limited\s+liability|llc|company|partnership|entity|bank|trust|non-?profit)',
                    after_l,
                ):
                    continue
                if re.search(r'(?:principal\s+(?:place\s+of\s+business|office)\s+at|located\s+at|address\s+at)[^.;]{0,60}$', before_l):
                    continue
                if re.search(CONTRACT_TITLE_WORDS, span_clean_ws, re.I) and not re.search(LEGAL_SUFFIXES, span_clean_ws, re.I):
                    continue

                if e["label"] == "person":
                    if re.search(r'\b(attn|attention|representative|president|ceo|cfo|chief|director|officer|mr\.|ms\.|dr\.|secretary|by\s*:)\s*[:\-]?\s*$', before_l):
                        continue
                    if re.search(r'^\s*,?\s*(?:president|ceo|cfo|chief|director|officer|representative|chairman)', after_l):
                        continue
                    if not (
                        re.search(r'\b(between|and|among)\s+$', before_l)
                        or re.search(r'^\s*,?\s*\(\s*["“\']', after_l)
                        or e["score"] >= 0.72
                    ):
                        continue

                score = float(e["score"])
                if re.search(LEGAL_SUFFIXES, span_clean_ws, re.I):
                    score += 0.15
                if re.search(r'^\s*,?\s*\(\s*(?:herein|hereinafter|referred|["“\'])', after_l):
                    score += 0.12
                if re.search(r'\b(between|and|among)\s+$', before_l):
                    score += 0.08

                if score < 0.56:
                    continue

                ent = _make_entity(ch, e["start"], e["end"], "CONTRACT_PARTY", min(0.99, score))
                if ent:
                    ent["_dedup_key"] = n_eval
                    raw_ents.append(ent)

        # Deduplicate & merge aliases using stripped legal-name key
        raw_ents.sort(key=lambda x: (-len(x["_dedup_key"]), -x["confidence"]))
        merged = []
        for ent in raw_ents:
            n = ent["_dedup_key"]
            duplicate = False
            for kept in merged:
                kn = kept["_dedup_key"]
                if n == kn or (len(n) >= 3 and n in kn) or (len(kn) >= 3 and kn in n):
                    duplicate = True
                    break
            if not duplicate:
                merged.append(ent)

        merged.sort(key=lambda x: (-x["confidence"], x["page_number"], x["start"]))
        if len(merged) > 2:
            merged = merged[:2] + [m for m in merged[2:4] if m["confidence"] >= 0.76]

        for m in merged:
            m.pop("_dedup_key", None)
        return merged

    def extract_agreement_date(self, doc_chunks: Sequence[dict]) -> List[dict]:
        if not doc_chunks:
            return []
        max_page = max(c["page_number"] for c in doc_chunks)
        target_chunks = [
            c for c in doc_chunks
            if (c["page_number"] == 1 and c.get("chunk_number", 1) <= 3)
            or (c["page_number"] == 2 and c.get("chunk_number", 1) == 1)
            or (
                c["page_number"] >= max(1, max_page - 1)
                and re.search(r'\b(witness\s+whereof|executed|dated)\b', clean_1to1(c["text"]), re.I)
            )
        ]
        scored = []
        for ch in target_chunks:
            flat = clean_1to1(ch["text"])
            for m in DATE_REGEX.finditer(flat):
                iso = norm_date(m.group(0))
                if not iso:
                    continue
                before = flat[max(0, m.start() - 90):m.start()].lower()
                after = flat[m.end():min(len(flat), m.end() + 50)].lower()
                score = 0.55
                if ch["page_number"] == 1 and ch.get("chunk_number", 1) == 1:
                    score += 0.15
                if re.search(
                    r'\b(dated\s+as\s+of|made\s+(?:and\s+entered\s+into\s+)?as\s+of|'
                    r'entered\s+into\s+(?:as\s+of|on)|as\s+of\s+(?:the\s+)?|'
                    r'effective\s+as\s+of|made\s+this|dated)\b',
                    before,
                ):
                    score += 0.25
                if re.search(r'\b(effective\s+date|agreement\s+date)\b', after):
                    score += 0.10
                if re.search(
                    r'\b(expir|terminat|prior\s+agreement|original\s+agreement|'
                    r'amended|supersed|filed|form\s+10|copyright|payable|due\s+on)\b',
                    before,
                ):
                    score -= 0.45
                ent = _make_entity(ch, m.start(), m.end(), "AGREEMENT_DATE", max(0.05, min(0.99, score)), iso)
                if ent:
                    scored.append((score, ch["page_number"], ch["start_char"] + m.start(), ent))

        if not scored:
            return []
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        best_score, _, _, best_ent = scored[0]
        return [best_ent] if best_score >= 0.55 else []

    def extract_jurisdiction(self, doc_chunks: Sequence[dict]) -> List[dict]:
        gov_chunks = [c for c in doc_chunks if GOV_LAW_CUE.search(clean_1to1(c["text"]))]
        if not gov_chunks:
            return []

        candidates = []
        for ch in gov_chunks:
            flat = clean_1to1(ch["text"])
            for m in GOV_LAW_DIRECT.finditer(flat):
                j_norm = norm_jurisdiction(m.group(1))
                if len(j_norm) < 3 or j_norm in BAD_JURISDICTIONS:
                    continue
                window = flat[max(0, m.start() - 120):min(len(flat), m.end() + 80)].lower()
                score = 0.93 if re.search(r'\b(govern|construed|enforced|interpreted|choice\s+of\s+law)\b', window) else 0.72
                ent = _make_entity(ch, m.start(1), m.end(1), "JURISDICTION", score, j_norm)
                if ent:
                    candidates.append((score, ent))

        batch_txts = [clean_1to1(c["text"]) for c in gov_chunks]
        batch_preds = self._infer_batch(batch_txts, ["state", "country", "province"], threshold=0.50)
        for ch, flat, preds in zip(gov_chunks, batch_txts, batch_preds):
            for e in preds:
                j_norm = norm_jurisdiction(e["text"])
                if len(j_norm) < 3 or j_norm in BAD_JURISDICTIONS:
                    continue
                window = flat[max(0, e["start"] - 140):min(len(flat), e["end"] + 60)].lower()
                if not re.search(r'\b(govern|construed|laws?\s+of|applicable\s+law|jurisdiction)\b', window):
                    continue
                score = min(0.95, float(e["score"]) + (0.10 if "govern" in window else 0.0))
                ent = _make_entity(ch, e["start"], e["end"], "JURISDICTION", score, j_norm)
                if ent:
                    candidates.append((score, ent))

        if not candidates:
            return []
        candidates.sort(key=lambda x: -x[0])
        return [candidates[0][1]]

    def extract_from_chunks(self, doc_chunks: Sequence[dict], document_id: Optional[str] = None) -> dict:
        """Run full hybrid NER pipeline on a single document's chunks."""
        ordered = sorted(
            doc_chunks,
            key=lambda c: (c["page_number"], c.get("chunk_number", 0), c.get("start_char", 0)),
        )
        doc_id = document_id or (ordered[0]["document_id"] if ordered else "UNKNOWN")
        entities = (
            self.extract_agreement_type(ordered)
            + self.extract_parties(ordered)
            + self.extract_agreement_date(ordered)
            + self.extract_jurisdiction(ordered)
        )
        return {"document_id": doc_id, "entities": entities}

    def extract_from_document(self, document_record: dict) -> dict:
        """Convenience wrapper for live Streamlit uploads using page-level document_record."""
        chunks = chunk_document_pages(document_record)
        return self.extract_from_chunks(chunks, document_id=document_record.get("document_id"))

    def process_chunks_jsonl(
        self,
        chunks_jsonl_path: str,
        output_jsonl_path: str,
        doc_ids: Optional[Sequence[str]] = None,
        progress_every: int = 100,
    ) -> List[dict]:
        """Batch-process chunks.jsonl and write standardized extracted_entities.jsonl."""
        id_filter = set(doc_ids) if doc_ids is not None else None
        chunks_by_doc: Dict[str, List[dict]] = defaultdict(list)
        with open(chunks_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                ch = json.loads(line)
                if id_filter is None or ch["document_id"] in id_filter:
                    chunks_by_doc[ch["document_id"]].append(ch)

        ordered_ids = list(doc_ids) if doc_ids is not None else sorted(chunks_by_doc.keys())
        records = []
        os.makedirs(os.path.dirname(output_jsonl_path) or ".", exist_ok=True)
        with open(output_jsonl_path, "w", encoding="utf-8") as out_f:
            for idx, d_id in enumerate(ordered_ids, 1):
                rec = self.extract_from_chunks(chunks_by_doc.get(d_id, []), document_id=d_id)
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
                if progress_every and idx % progress_every == 0:
                    print(f"[ContractNER] Processed {idx}/{len(ordered_ids)} documents...")
        return records


# Module-level cached helper for Streamlit / simple imports
_DEFAULT_NER: Optional[ContractNER] = None


def get_ner_engine(model_name: str = "urchade/gliner_medium-v2.1") -> ContractNER:
    global _DEFAULT_NER
    if _DEFAULT_NER is None:
        _DEFAULT_NER = ContractNER(model_name=model_name)
    return _DEFAULT_NER


def extract_entities(document_or_chunks, document_id: Optional[str] = None) -> dict:
    """Unified entry point accepting either a document_record dict or a list of chunk dicts."""
    engine = get_ner_engine()
    if isinstance(document_or_chunks, dict) and "pages" in document_or_chunks:
        return engine.extract_from_document(document_or_chunks)
    return engine.extract_from_chunks(document_or_chunks, document_id=document_id)
