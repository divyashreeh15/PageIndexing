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
    Indexes pages with their text, tables, and metadata.
    Enhanced with financial stopwords, bigrams, and synonym-aware search.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = []      # list of {"page_num": int, "tokens": list, "raw_text": str}
        self.doc_lengths = []
        self.avg_doc_length = 0
        self.df = Counter()      # document frequency for each term
        self.n_docs = 0
        self.term_freqs = []     # per-document term frequencies

    def add_document(self, page_num: int, text: str, tables_markdown: str = ""):
        """Add a page (text + tables) to the index."""
        combined = text + "\n" + tables_markdown
        tokens = self._tokenize(combined)
        # Add bigrams for multi-word financial terms
        bigrams = self._make_bigrams(tokens)
        all_tokens = tokens + bigrams
        tf = Counter(all_tokens)

        self.documents.append({
            "page_num": page_num,
            "tokens": all_tokens,
            "raw_text": text,
            "tables_markdown": tables_markdown,
        })
        self.doc_lengths.append(len(all_tokens))
        self.term_freqs.append(tf)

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
        """Compute BM25 score for a document against query tokens."""
        score = 0.0
        tf = self.term_freqs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]

        for term in query_tokens:
            if term not in self.df:
                continue

            # IDF component
            n_containing = self.df[term]
            idf = math.log((self.n_docs - n_containing + 0.5) / (n_containing + 0.5) + 1.0)

            # TF component with length normalization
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
        and financial stopword removal.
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
            )
        return index


def build_bm25_index(extraction_result: dict) -> BM25Index:
    """
    Build a BM25 index from table extraction results.
    Each page becomes one document with its narrative text + table markdown combined.
    """
    index = BM25Index()

    for page in extraction_result["pages"]:
        tables_md = "\n".join(t["markdown"] for t in page.get("tables", []))
        index.add_document(
            page_num=page["page_num"],
            text=page["text"],
            tables_markdown=tables_md,
        )

    print(f"  BM25 index built: {index.n_docs} pages, {len(index.df)} unique terms")
    return index
