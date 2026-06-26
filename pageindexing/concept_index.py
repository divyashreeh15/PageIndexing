"""
Concept Index — maps financial concepts to page ranges at index time.

Zero LLM calls at query time. Acts as Channel 0 in retrieval.
Pre-computes "where does X live in this document" from the structure tree,
so queries like "what are the key risk factors" get instant page routing.

Covers ~60% of FinanceBench questions via 30 financial concept aliases.
"""

import json
import re
from pathlib import Path
from typing import Optional

# 30 financial concept aliases covering ~60% of FinanceBench questions
CONCEPT_ALIASES = {
    "revenue": ["revenue", "sales", "turnover", "net revenues", "total revenues"],
    "net_income": ["net income", "net earnings", "net profit", "net loss"],
    "operating_income": ["operating income", "operating profit", "income from operations"],
    "gross_profit": ["gross profit", "gross margin"],
    "ebitda": ["ebitda", "earnings before interest"],
    "eps": ["earnings per share", "eps", "diluted eps", "basic eps"],
    "balance_sheet": ["balance sheet", "financial position", "financial condition"],
    "cash_flow": ["cash flow", "cash flows", "operating activities"],
    "total_assets": ["total assets"],
    "total_debt": ["total debt", "long-term debt", "short-term debt", "borrowings"],
    "equity": ["stockholders equity", "shareholders equity", "total equity"],
    "capex": ["capital expenditures", "capex", "property plant and equipment"],
    "dividends": ["dividends", "dividend per share"],
    "risk_factors": ["risk factors", "item 1a", "principal risks"],
    "mda": ["management discussion", "md&a", "item 7", "results of operations"],
    "revenue_recognition": ["revenue recognition", "asc 606", "performance obligations"],
    "income_tax": ["income tax", "tax provision", "effective tax rate", "deferred tax"],
    "segment": ["segment", "business segment", "reportable segment", "operating segment"],
    "goodwill": ["goodwill", "intangible assets", "impairment"],
    "leases": ["leases", "operating lease", "finance lease", "asc 842", "right-of-use"],
    "commitments": ["commitments", "contingencies", "legal proceedings", "item 3"],
    "stock_compensation": ["stock compensation", "share-based", "stock-based", "rsu"],
    "acquisitions": ["acquisitions", "business combinations", "mergers", "purchase price"],
    "restructuring": ["restructuring", "severance", "impairment charges"],
    "guidance": ["guidance", "outlook", "forward-looking", "fiscal year"],
    "auditor": ["auditor", "audit opinion", "independent registered", "ernst", "deloitte", "kpmg", "pwc"],
    "controls": ["internal controls", "icfr", "sox", "material weakness"],
    "shares_outstanding": ["shares outstanding", "common shares", "weighted average shares"],
    "buyback": ["repurchase", "buyback", "share repurchase"],
    "competition": ["competition", "competitive", "item 1b", "market competition"],
}


class ConceptIndex:
    """
    Maps financial concepts to page ranges at index time.
    Zero LLM calls at query time. Acts as Channel 0 in retrieval.
    """

    def __init__(self):
        self.concept_map: dict[str, list[int]] = {}  # concept_key -> [page numbers]
        self.doc_name: str = ""

    def build(self, tree_path: str, pdf_path: str) -> dict:
        """Build concept index from heuristic tree output."""
        with open(tree_path, encoding="utf-8") as f:
            tree = json.load(f)

        self.doc_name = Path(pdf_path).stem
        self.concept_map = {}

        # Tree can be a dict with 'structure' key or a list
        structure = tree.get("structure", tree) if isinstance(tree, dict) else tree
        if isinstance(structure, list):
            for node in structure:
                self._walk_tree(node)
        else:
            self._walk_tree(structure)

        return self.concept_map

    def _walk_tree(self, node: dict, depth: int = 0):
        """Recursively walk tree, matching node titles to concept aliases."""
        title = node.get("title", "").lower()
        start = node.get("start_index", 0)
        end = node.get("end_index", start)
        pages = list(range(start, end + 1))

        for concept_key, aliases in CONCEPT_ALIASES.items():
            if any(alias in title for alias in aliases):
                existing = self.concept_map.get(concept_key, [])
                # Merge and deduplicate page ranges
                self.concept_map[concept_key] = sorted(set(existing + pages))

        for child in node.get("nodes", []):
            self._walk_tree(child, depth + 1)

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """
        Match question to concepts, return scored page candidates.
        Returns list of {page, score, source} dicts.
        """
        question_lower = question.lower()
        hits: dict[int, float] = {}  # page -> best score
        matched_concepts = []

        for concept_key, aliases in CONCEPT_ALIASES.items():
            if concept_key not in self.concept_map:
                continue
            score = self._match_score(question_lower, aliases)
            if score > 0:
                matched_concepts.append((concept_key, score))
                for page in self.concept_map[concept_key]:
                    hits[page] = max(hits.get(page, 0), score)

        # Sort by score, return top_k
        ranked = sorted(hits.items(), key=lambda x: x[1], reverse=True)
        return [
            {"page": p, "score": s, "source": "concept"}
            for p, s in ranked[:top_k]
        ]

    def _match_score(self, question: str, aliases: list[str]) -> float:
        """Score 0.0-1.0: how well the question matches this concept's aliases."""
        best = 0.0
        for alias in aliases:
            if alias in question:
                # Longer alias match = higher confidence
                score = min(1.0, len(alias.split()) * 0.25)
                best = max(best, score)
        return best

    def save(self, output_dir: str) -> str:
        path = f"{output_dir}/{self.doc_name}_concept.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"doc": self.doc_name, "concepts": self.concept_map}, f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "ConceptIndex":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        idx = cls()
        idx.doc_name = data["doc"]
        idx.concept_map = data["concepts"]
        return idx
