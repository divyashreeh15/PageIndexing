"""
BM25 keyword index for exact-match retrieval.
Catches specific financial terms, dollar amounts, dates, tickers that 
vector embeddings would approximate (and get wrong).

Enhanced with:
- Financial stopword removal
- Multi-currency tokenization (₹, €, £, ¥, etc.)
- Parenthetical negative detection
- Financial term synonym expansion at query time
- Bigram indexing for multi-word financial terms
"""

import json
import math
import os
import re
import logging
from collections import Counter

from .financial_cleanup import FINANCIAL_STOPWORDS, expand_financial_query

logger = logging.getLogger(__name__)


class BM25Index:
    """
    Okapi BM25 index optimized for financial document retrieval.
    Indexes pages with multi-field support: section headings, page content,
    table text, and footnotes — each with field-specific boosts.
    Enhanced with financial stopwords, bigrams, and synonym-aware search.
    """

    # Field boost weights — headings and tables are more important per-token
    FIELD_BOOSTS = {
        'heading': 3.0,      # section headings are high-signal
        'content': 1.0,      # narrative body text (baseline)
        'tables': 2.0,       # table content has precise financial data
        'footnotes': 1.5,    # footnotes contain important qualifications
    }

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = []      # list of {"page_num": int, "tokens": list, "raw_text": str}
        self.doc_lengths = []
        self.avg_doc_length = 0
        self.df = Counter()      # document frequency for each term
        self.n_docs = 0
        self.term_freqs = []     # per-document term frequencies
        # Multi-field: per-document field-level term frequencies
        self.field_term_freqs = []  # list of {"heading": Counter, "content": Counter, ...}

    def add_document(self, page_num: int, text: str, tables_markdown: str = "",
                     section_heading: str = "", footnotes_text: str = ""):
        """Add a page to the index with multi-field support."""
        # Tokenize each field separately
        heading_tokens = self._tokenize(section_heading) if section_heading else []
        content_tokens = self._tokenize(text)
        table_tokens = self._tokenize(tables_markdown) if tables_markdown else []
        footnote_tokens = self._tokenize(footnotes_text) if footnotes_text else []

        # Combined tokens for backward compatibility (df, doc_lengths)
        combined = text + "\n" + tables_markdown
        tokens = self._tokenize(combined)
        bigrams = self._make_bigrams(tokens)
        all_tokens = tokens + bigrams

        # Field-level term frequencies (with bigrams per field)
        field_tfs = {
            'heading': Counter(heading_tokens + self._make_bigrams(heading_tokens)),
            'content': Counter(content_tokens + self._make_bigrams(content_tokens)),
            'tables': Counter(table_tokens + self._make_bigrams(table_tokens)),
            'footnotes': Counter(footnote_tokens + self._make_bigrams(footnote_tokens)),
        }

        tf = Counter(all_tokens)

        self.documents.append({
            "page_num": page_num,
            "tokens": all_tokens,
            "raw_text": text,
            "tables_markdown": tables_markdown,
            "section_heading": section_heading,
        })
        self.doc_lengths.append(len(all_tokens))
        self.term_freqs.append(tf)
        self.field_term_freqs.append(field_tfs)

        for term in set(all_tokens):
            self.df[term] += 1

        self.n_docs = len(self.documents)
        self.avg_doc_length = sum(self.doc_lengths) / self.n_docs if self.n_docs else 0

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Search the index with financial synonym expansion.
        Returns list of:
        [{"page_num": int, "score": float, "raw_text": str, "tables_markdown": str}]
        """
        # Expand query with financial synonyms for better recall
        expanded_query = expand_financial_query(query)
        query_tokens = self._tokenize(expanded_query)
        # Also add bigrams from original query for phrase matching
        original_tokens = self._tokenize(query)
        query_bigrams = self._make_bigrams(original_tokens)
        all_query_tokens = query_tokens + query_bigrams

        scores = []

        for idx in range(self.n_docs):
            score = self._score_document(idx, all_query_tokens)
            if score > 0:
                scores.append({
                    "page_num": self.documents[idx]["page_num"],
                    "score": round(score, 4),
                    "raw_text": self.documents[idx]["raw_text"],
                    "tables_markdown": self.documents[idx]["tables_markdown"],
                })

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]

    def _score_document(self, doc_idx: int, query_tokens: list) -> float:
        """Compute multi-field BM25 score for a document against query tokens.

        Each field (heading, content, tables, footnotes) has its own term
        frequencies and a boost weight. The final score is the sum of
        field-boosted BM25 contributions, which means a match in a heading
        counts 3x more than a match in body text.
        """
        score = 0.0
        doc_len = self.doc_lengths[doc_idx]

        # Use multi-field scoring if field data is available
        if self.field_term_freqs and doc_idx < len(self.field_term_freqs):
            field_tfs = self.field_term_freqs[doc_idx]
            for term in query_tokens:
                if term not in self.df:
                    continue

                # IDF component (shared across fields)
                n_containing = self.df[term]
                idf = math.log((self.n_docs - n_containing + 0.5) / (n_containing + 0.5) + 1.0)

                # Sum boosted TF across fields
                boosted_tf = 0.0
                for field_name, field_counter in field_tfs.items():
                    term_freq = field_counter.get(term, 0)
                    if term_freq > 0:
                        boost = self.FIELD_BOOSTS.get(field_name, 1.0)
                        boosted_tf += term_freq * boost

                # Apply BM25 length normalization to the boosted TF
                tf_norm = (boosted_tf * (self.k1 + 1)) / (
                    boosted_tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
                )
                score += idf * tf_norm
        else:
            # Fallback: single-field scoring (backward compat with old indexes)
            tf = self.term_freqs[doc_idx]
            for term in query_tokens:
                if term not in self.df:
                    continue
                n_containing = self.df[term]
                idf = math.log((self.n_docs - n_containing + 0.5) / (n_containing + 0.5) + 1.0)
                term_freq = tf.get(term, 0)
                tf_norm = (term_freq * (self.k1 + 1)) / (
                    term_freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
                )
                score += idf * tf_norm

        return score

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenize text for BM25 indexing.
        Preserves financial terms: dollar amounts, percentages, dates, tickers.
        Enhanced with multi-currency support, parenthetical negatives,
        fiscal year context, company entity recognition, and financial stopword removal.
        """
        text = text.lower()

        # Preserve common financial patterns before splitting
        tokens = re.findall(
            r'(?:us)?\$[\d,]+\.?\d*[bmkt]?'   # USD amounts ($, US$)
            r'|[€£¥₹₩][\d,]+\.?\d*[bmkt]?'    # other currency amounts
            r'|[\d,]+\.?\d*%'                    # percentages
            r'|fy\d{2,4}'                        # fiscal years
            r'|q[1-4]\s*\d{2,4}'               # quarters
            r'|10-[kq]'                          # SEC filing types
            r'|20-f'                             # foreign filer
            r'|8-k'                             # current report
            r'|s-[1234]'                         # registration statements
            r'|ebitda'                           # EBITDA (keep as single token)
            r'|eps'                              # EPS
            r'|capex'                            # capex
            r'|gaap'                             # GAAP
            r'|non-gaap'                         # non-GAAP
            r'|yoy|y-o-y|year-over-year'        # year over year
            r'|qoq|q-o-q|quarter-over-quarter'  # quarter over quarter
            r'|pp&e|ppe|ppne'                   # property plant & equipment variants
            r'|sg&a|sga'                         # selling general admin
            r'|r&d'                              # research & development
            r'|d&a'                              # depreciation & amortization
            r'|m&a'                              # mergers & acquisitions
            r'|roi|roa|roe|roic|roce'           # return ratios
            r'|fcf|ocf'                          # cash flow abbreviations
            r'|dso|dpo|dio'                      # working capital metrics
            r'|cagr'                             # compound annual growth rate
            r'|ltm|ttm|ntm'                     # trailing/next twelve months
            r'|[a-z]{1,5}\d{0,4}'              # words and tickers
            r'|\([\d,]+\.?\d*\)'               # parenthetical negatives
            r'|-[\d,]+\.?\d*'                   # explicit negatives
            r'|\d[\d,]*\.?\d*'                  # plain numbers
            , text
        )

        # Remove financial stopwords and very short tokens
        tokens = [
            t for t in tokens
            if (len(t) >= 2 or re.match(r'\d', t))
            and t not in FINANCIAL_STOPWORDS
        ]

        # Extract fiscal year context tokens (e.g., "year ended december 2023" → "fiscal_2023")
        fiscal_matches = re.findall(
            r'(?:fiscal\s*year|year\s*ended|ended)\s*(?:\w+\s+\d{1,2},?\s*)?(\d{4})',
            text
        )
        for year in fiscal_matches:
            tokens.append(f"fiscal_{year}")

        # Normalize scale tokens: "$1.2 billion" and "$1,200 million" should match
        scale_matches = re.findall(
            r'([\d,.]+)\s*(billion|million|thousand|trillion)',
            text
        )
        for val_str, scale in scale_matches:
            tokens.append(f"{val_str}_{scale}")

        return tokens

    def _make_bigrams(self, tokens: list) -> list[str]:
        """Create bigrams for multi-word financial term matching."""
        if len(tokens) < 2:
            return []
        return [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]

    def save(self, path: str):
        """Save index to JSON for reuse."""
        data = {
            "k1": self.k1,
            "b": self.b,
            "documents": [
                {
                    "page_num": d["page_num"],
                    "raw_text": d["raw_text"],
                    "tables_markdown": d["tables_markdown"],
                    "section_heading": d.get("section_heading", ""),
                }
                for d in self.documents
            ],
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"  BM25 index saved: {path} ({self.n_docs} pages)")

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        """Load a saved index."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        index = cls(k1=data.get("k1", 1.5), b=data.get("b", 0.75))
        for doc in data["documents"]:
            index.add_document(
                page_num=doc["page_num"],
                text=doc["raw_text"],
                tables_markdown=doc.get("tables_markdown", ""),
                section_heading=doc.get("section_heading", ""),
            )
        return index


def build_bm25_index(extraction_result: dict, tree_structure: list = None) -> BM25Index:
    """
    Build a multi-field BM25 index from table extraction results.
    Each page becomes one document with separate fields:
    - section_heading: from tree structure (which section this page belongs to)
    - content: narrative text (markdown)
    - tables: table markdown
    - footnotes: detected footnotes on the page

    If tree_structure is provided, pages are annotated with their section heading
    for boosted heading-field indexing.
    """
    index = BM25Index()

    # Build page → section heading mapping from tree structure
    page_sections = {}
    if tree_structure:
        _map_pages_to_sections(tree_structure, page_sections)

    for page in extraction_result["pages"]:
        tables_md = "\n".join(t["markdown"] for t in page.get("tables", []))
        footnotes_text = "\n".join(
            f"{fn.get('marker', '')} {fn.get('text', '')}"
            for fn in page.get("footnotes", [])
        )
        section_heading = page_sections.get(page["page_num"], "")

        index.add_document(
            page_num=page["page_num"],
            text=page["text"],
            tables_markdown=tables_md,
            section_heading=section_heading,
            footnotes_text=footnotes_text,
        )

    print(f"  BM25 index built: {index.n_docs} pages, {len(index.df)} unique terms"
          f"{', with section headings' if tree_structure else ''}")
    return index


def _map_pages_to_sections(nodes: list, page_sections: dict, parent_title: str = ""):
    """Recursively map page numbers to their section headings from the tree."""
    for node in nodes:
        title = node.get("title", "")
        full_title = f"{parent_title} > {title}" if parent_title else title
        start = node.get("start_index", 0)
        end = node.get("end_index", start)
        # Assign the most specific (deepest) section title to each page
        for p in range(start, end + 1):
            page_sections[p] = full_title
        # Recurse into children (children override parent — more specific)
        if node.get("nodes"):
            _map_pages_to_sections(node["nodes"], page_sections, full_title)
