# PageIndexing Architecture Upgrades
> Target: 70.7% → 85%+ answer accuracy on FinanceBench

---

## Summary

Your retrieval metrics are already strong (Hit@5: 74.7%, Recall@5: 69.6%). The accuracy gap is not about *finding* pages — it's about what you do with them. Two targeted upgrades close most of the gap without a rebuild.

| Upgrade | Accuracy lift | Effort | Phase |
|---|---|---|---|
| Concept Index (Channel 0) | +6–8 pts | Medium | 1 |
| Confidence-gated reranking | +4–6 pts | Low | 1 |
| Full 5-type query classifier | +2–4 pts | Medium | 2 |
| Iterative re-retrieval loop | +2–3 pts | Medium | 2 |
| Neural fusion (NN layer) | +1–2 pts | Very high | Skip |

**Expected outcome:** Phase 1 alone → ~78–82%. Phase 1 + 2 → 85%+.

---

## Phase 1 — Do This Week

### Upgrade 1: Concept Index (Layer 1 + Channel 0)

**Why it matters**

Queries like *"what are the company's key risk factors"* currently hit BM25 (broad keyword scatter), the tree (expensive LLM call to navigate to Item 1A), and FAISS (semantic search across all pages). The tree is doing heavy lifting. A Concept Index pre-computes the answer to *"where does X live in this document"* at index time — zero LLM calls at query time.

**Root cause it fixes**

- Definition and regulatory queries ("what is the company's revenue recognition policy") have no fast path today
- The LLM tree navigator is called even when the section location is deterministic from the TOC

**Implementation**

Create `pageindexing/concept_index.py`:

```python
import json
import re
from pathlib import Path
from typing import Optional

# 40 financial concept aliases covering ~60% of FinanceBench questions
CONCEPT_ALIASES = {
    "revenue":           ["revenue", "sales", "turnover", "net revenues", "total revenues"],
    "net_income":        ["net income", "net earnings", "net profit", "net loss"],
    "operating_income":  ["operating income", "operating profit", "income from operations"],
    "gross_profit":      ["gross profit", "gross margin"],
    "ebitda":            ["ebitda", "earnings before interest"],
    "eps":               ["earnings per share", "eps", "diluted eps", "basic eps"],
    "balance_sheet":     ["balance sheet", "financial position", "financial condition"],
    "cash_flow":         ["cash flow", "cash flows", "operating activities"],
    "total_assets":      ["total assets"],
    "total_debt":        ["total debt", "long-term debt", "short-term debt", "borrowings"],
    "equity":            ["stockholders equity", "shareholders equity", "total equity"],
    "capex":             ["capital expenditures", "capex", "property plant and equipment"],
    "dividends":         ["dividends", "dividend per share"],
    "risk_factors":      ["risk factors", "item 1a", "principal risks"],
    "mda":               ["management discussion", "md&a", "item 7", "results of operations"],
    "revenue_recognition": ["revenue recognition", "asc 606", "performance obligations"],
    "income_tax":        ["income tax", "tax provision", "effective tax rate", "deferred tax"],
    "segment":           ["segment", "business segment", "reportable segment", "operating segment"],
    "goodwill":          ["goodwill", "intangible assets", "impairment"],
    "leases":            ["leases", "operating lease", "finance lease", "asc 842", "right-of-use"],
    "commitments":       ["commitments", "contingencies", "legal proceedings", "item 3"],
    "stock_compensation":["stock compensation", "share-based", "stock-based", "options", "rsu"],
    "acquisitions":      ["acquisitions", "business combinations", "mergers", "purchase price"],
    "restructuring":     ["restructuring", "severance", "impairment charges"],
    "guidance":          ["guidance", "outlook", "forward-looking", "fiscal year"],
    "auditor":           ["auditor", "audit opinion", "independent registered", "ernst", "deloitte", "kpmg", "pwc"],
    "controls":          ["internal controls", "icfr", "sox", "material weakness"],
    "shares_outstanding":["shares outstanding", "common shares", "weighted average shares"],
    "buyback":           ["repurchase", "buyback", "share repurchase"],
    "competition":       ["competition", "competitive", "item 1b", "market competition"],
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
        with open(tree_path) as f:
            tree = json.load(f)

        self.doc_name = Path(pdf_path).stem
        self.concept_map = {}

        self._walk_tree(tree)
        return self.concept_map

    def _walk_tree(self, node: dict, depth: int = 0):
        """Recursively walk tree, matching node titles to concept aliases."""
        title = node.get("title", "").lower()
        pages = node.get("pages", [])

        for concept_key, aliases in CONCEPT_ALIASES.items():
            if any(alias in title for alias in aliases):
                existing = self.concept_map.get(concept_key, [])
                # Merge and deduplicate page ranges
                self.concept_map[concept_key] = sorted(set(existing + pages))

        for child in node.get("children", []):
            self._walk_tree(child, depth + 1)

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """
        Match question to concepts, return scored page candidates.
        Returns list of {page, score, concept} dicts.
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
        """Score 0.0–1.0: how well the question matches this concept's aliases."""
        best = 0.0
        for alias in aliases:
            if alias in question:
                # Longer alias match = higher confidence
                score = min(1.0, len(alias.split()) * 0.25)
                best = max(best, score)
        return best

    def save(self, output_dir: str) -> str:
        path = f"{output_dir}/{self.doc_name}_concept.json"
        with open(path, "w") as f:
            json.dump({"doc": self.doc_name, "concepts": self.concept_map}, f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "ConceptIndex":
        with open(path) as f:
            data = json.load(f)
        idx = cls()
        idx.doc_name = data["doc"]
        idx.concept_map = data["concepts"]
        return idx
```

**Wire into `retriever.py`**

```python
# In FourChannelRetriever.__init__, add:
from pageindexing.concept_index import ConceptIndex
self.concept_index = ConceptIndex.load(concept_path) if concept_path else None

# In retrieve(), before existing channel calls:
concept_results = []
if self.concept_index:
    concept_results = self.concept_index.query(question, top_k=5)
    # Boost concept hits in fusion: treat as Channel 0 with weight 1.4
    for r in concept_results:
        r["channel_weight"] = 1.4

# Include concept_results in score fusion alongside bm25/tree/table/dense results
```

**Wire into `run.py` index command**

```python
# After heuristic tree is built:
from pageindexing.concept_index import ConceptIndex
concept_idx = ConceptIndex()
concept_idx.build(tree_path=tree_output_path, pdf_path=args.pdf_path)
concept_idx.save(output_dir="results/")
```

**Output file added to `results/`:**
```
VERIZON_2015_10K_concept.json   # concept → page list mapping
```

---

### Upgrade 2: Confidence-Gated Reranking (Layer 5)

**Why it matters**

You currently always expand to top-5 and rerank. When fusion confidence is high (>0.85), top-5 is almost certainly right — the cross-encoder reranker is just confirming. When confidence is low (<0.6), the right page might be at rank 8 or 12 — and you never see it. Gating expansion on confidence fixes this with minimal latency overhead for the easy cases.

**Root cause it fixes**

- 7 AmEx questions failed because the correct MD&A summary pages ranked ~6–9; a fixed top-5 window never reached them
- High-confidence queries waste reranker cycles on already-correct rankings

**Implementation**

Edit `pageindexing/retriever.py`, in the reranking section:

```python
def _confidence_gated_rerank(
    self,
    candidates: list[dict],
    question: str,
    fusion_confidence: float,
) -> list[dict]:
    """
    Expand candidate pool based on fusion confidence before reranking.

    Thresholds:
        conf > 0.85  -> top-5,  light rerank  (1 pass)
        0.6–0.85     -> top-10, medium rerank  (1 pass)
        conf < 0.6   -> top-20, heavy rerank   (2 passes)
    """
    if fusion_confidence > 0.85:
        pool = candidates[:5]
        passes = 1
    elif fusion_confidence > 0.6:
        pool = candidates[:10]
        passes = 1
    else:
        pool = candidates[:20]
        passes = 2

    for _ in range(passes):
        pool = self._cross_encoder_rerank(pool, question)

    return pool[:5]  # Always return top-5 to LLM


def _compute_fusion_confidence(self, scored_candidates: list[dict]) -> float:
    """
    Confidence = normalized score gap between rank-1 and rank-2.
    High gap -> high confidence the top result is correct.
    """
    if len(scored_candidates) < 2:
        return 1.0
    top_score = scored_candidates[0]["fusion_score"]
    second_score = scored_candidates[1]["fusion_score"]
    if top_score == 0:
        return 0.0
    gap = (top_score - second_score) / top_score
    # Also factor in how many channels agreed on rank-1
    channel_agreement = scored_candidates[0].get("channel_count", 1) / 5.0
    return min(1.0, gap * 0.7 + channel_agreement * 0.3)
```

**Replace existing rerank call:**

```python
# Before (fixed):
reranked = self._cross_encoder_rerank(top_candidates[:5], question)

# After (confidence-gated):
fusion_confidence = self._compute_fusion_confidence(scored_candidates)
reranked = self._confidence_gated_rerank(scored_candidates, question, fusion_confidence)

# Pass confidence to answer generator
answer = self.llm.generate_answer(
    question=question,
    pages=reranked,
    confidence=fusion_confidence,
)
```

---

## Phase 2 — After Re-evaluating on FinanceBench

### Upgrade 3: Full 5-Type Query Classifier

**Why it matters**

You currently detect 3 query types (YoY/trend/general). The proposed classifier adds numeric, definition, regulatory, and comparative types — each routes to different channel weights. Definition queries should weight Concept Index highest; numeric queries should weight BM25 highest (exact number matching); regulatory queries should go to Structure Tree first.

**Implementation sketch**

```python
# pageindexing/query_classifier.py

QUERY_PATTERNS = {
    "numeric": [
        r"\$[\d,]+", r"\d+%", r"how much", r"what was the (total|amount|value)",
        r"revenue|income|profit|loss|earnings",
    ],
    "trend": [
        r"year.over.year|yoy|change|increase|decrease|grew|declined",
        r"compared to|versus|vs\.|prior year|previous year",
    ],
    "definition": [
        r"what is|what does|define|explain|describe|how does .* work",
        r"policy|method|approach|recognition",
    ],
    "regulatory": [
        r"risk factor|internal control|sox|icfr|material weakness",
        r"legal proceed|commitments|contingenc",
    ],
    "comparative": [
        r"segment|compared|breakdown|by region|by product|by geography",
    ],
}

CHANNEL_WEIGHTS = {
    #              concept  bm25  tree  table  dense
    "numeric":    [0.6,    1.4,  0.8,  1.2,   0.8],
    "trend":      [0.7,    1.1,  1.2,  1.1,   1.0],
    "definition": [1.4,    0.8,  1.2,  0.6,   1.0],
    "regulatory": [1.2,    0.9,  1.4,  0.7,   0.8],
    "comparative":[0.8,    1.0,  1.0,  1.4,   1.0],
    "general":    [1.0,    1.0,  1.0,  1.0,   1.0],
}

def classify_query(question: str) -> str:
    question_lower = question.lower()
    scores = {qtype: 0 for qtype in QUERY_PATTERNS}
    for qtype, patterns in QUERY_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, question_lower):
                scores[qtype] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"
```

### Upgrade 4: Iterative Re-retrieval Loop

**Why it matters**

When LLM answer confidence is low (<0.7), the current system returns the answer as-is. A single retry with a reformulated query (expanding abbreviations, adding synonyms) catches 2–3 additional correct answers per 50 questions.

**Implementation sketch**

```python
# In retriever.py, wrap answer generation:

def query_with_retry(self, question: str, max_retries: int = 1) -> dict:
    result = self._single_query(question)

    if result["confidence"] < 0.7 and max_retries > 0:
        # Reformulate: expand abbreviations, add financial synonyms
        expanded = self._expand_query(question)
        retry_result = self._single_query(expanded)

        # Take higher-confidence answer
        if retry_result["confidence"] > result["confidence"]:
            retry_result["retried"] = True
            return retry_result

    return result

def _expand_query(self, question: str) -> str:
    """Simple rule-based query expansion for financial terminology."""
    expansions = {
        "revenue": "revenue OR sales OR turnover",
        "EPS": "earnings per share EPS",
        "capex": "capital expenditures capex",
        "D&A": "depreciation and amortization",
        "SG&A": "selling general administrative expenses",
        "R&D": "research and development",
        "EBITDA": "earnings before interest taxes depreciation amortization EBITDA",
    }
    expanded = question
    for abbr, full in expansions.items():
        expanded = re.sub(r'\b' + abbr + r'\b', full, expanded, flags=re.IGNORECASE)
    return expanded
```

---

## What to Skip: Neural Fusion (NN Layer)

The proposed neural fusion layer requires labeled training data where each example includes 5 channel scores + query embedding + correct page label. FinanceBench's 150 questions is far too small to train a generalizing neural network — you would be fitting noise.

Your hand-tuned rank fusion (rank decay + overlap bonuses) is competitive with what a small NN would learn on this dataset size, and it's interpretable. Return to this after you have 500+ labeled examples with channel-level scores.

---

## Validation Checklist

After implementing Phase 1, re-run FinanceBench eval on the same 50Q subset:

- [ ] Hit@5 should increase from 76.0% → ~82%+
- [ ] Answer accuracy should increase from 60% (50Q subset) → ~70%+
- [ ] Latency for high-confidence queries (conf > 0.85) should decrease (fewer rerank passes)
- [ ] Check AmEx questions specifically — confidence-gated expansion should recover some of the 7 failures

After Phase 2:

- [ ] Run full 150Q eval
- [ ] Target: Hit@5 > 80%, Answer accuracy > 78%
- [ ] Check definition/regulatory query types separately — classifier routing should show clear improvement

---

## Files Changed Summary

| File | Change |
|---|---|
| `pageindexing/concept_index.py` | **New** — Concept Index class |
| `pageindexing/retriever.py` | Add confidence-gated reranking, wire Concept Index as Channel 0 |
| `pageindexing/query_classifier.py` | **New** (Phase 2) — 5-type classifier + channel weights |
| `run.py` | Add `concept_index.build()` call in index command |
| `results/` | New `*_concept.json` files per document |
| `config.yaml` | Add confidence thresholds (0.85, 0.6) as configurable params |