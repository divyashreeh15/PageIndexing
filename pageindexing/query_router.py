"""
Query Router — classifies financial queries and assigns optimal channel weights.

Routes queries to the best retrieval channels based on query type:
- NUMERIC: "What was Q3 revenue?" → Prioritize table lookup + BM25
- TREND: "How did margins change YoY?" → Prioritize dense + structure
- DEFINITION: "What is EBITDA?" → Prioritize dense semantic search
- COMPARATIVE: "Apple vs Microsoft margin?" → Cross-doc + ratio analysis
- REGULATORY: "Does the 10-K mention risks?" → Tree navigation
- FACTUAL: "When was the filing date?" → BM25 exact match

Zero-cost heuristic classification (no LLM calls).
"""

import re
import logging

logger = logging.getLogger(__name__)


# ── Query type definitions with channel weight profiles ──────────────────────

CHANNEL_WEIGHTS = {
    "numeric": {
        "bm25": 2.0,
        "bm25_rank1": 25.0,
        "bm25_confidence": 15.0,
        "table": 18.0,
        "structure": 8.0,
        "dense": 4.0,
        "dense_overlap": 5.0,
        "overlap_bm25_table": 18.0,
        "overlap_bm25_struct": 8.0,
        "triple_overlap": 6.0,
        "statement_target": 14.0,
        "note_target": 15.0,
        "text_parsed_table": 15.0,
    },
    "trend": {
        "bm25": 1.5,
        "bm25_rank1": 12.0,
        "bm25_confidence": 6.0,
        "table": 12.0,
        "structure": 18.0,
        "dense": 7.0,
        "dense_overlap": 6.0,
        "overlap_bm25_table": 10.0,
        "overlap_bm25_struct": 14.0,
        "triple_overlap": 6.0,
        "statement_target": 10.0,
        "note_target": 12.0,
        "text_parsed_table": 10.0,
    },
    "mda": {
        "bm25": 1.2,
        "bm25_rank1": 8.0,
        "bm25_confidence": 4.0,
        "table": 8.0,
        "structure": 22.0,
        "dense": 8.0,
        "dense_overlap": 5.0,
        "overlap_bm25_table": 8.0,
        "overlap_bm25_struct": 15.0,
        "triple_overlap": 6.0,
        "statement_target": 8.0,
        "note_target": 12.0,
        "text_parsed_table": 8.0,
    },
    "definition": {
        "bm25": 1.5,
        "bm25_rank1": 12.0,
        "bm25_confidence": 8.0,
        "table": 8.0,
        "structure": 12.0,
        "dense": 10.0,
        "dense_overlap": 7.0,
        "overlap_bm25_table": 8.0,
        "overlap_bm25_struct": 10.0,
        "triple_overlap": 5.0,
        "statement_target": 8.0,
        "note_target": 15.0,
        "text_parsed_table": 8.0,
    },
    "regulatory": {
        "bm25": 1.8,
        "bm25_rank1": 15.0,
        "bm25_confidence": 10.0,
        "table": 8.0,
        "structure": 20.0,
        "dense": 6.0,
        "dense_overlap": 4.0,
        "overlap_bm25_table": 8.0,
        "overlap_bm25_struct": 12.0,
        "triple_overlap": 5.0,
        "statement_target": 8.0,
        "note_target": 15.0,
        "text_parsed_table": 8.0,
    },
    "factual": {
        "bm25": 2.5,
        "bm25_rank1": 28.0,
        "bm25_confidence": 18.0,
        "table": 12.0,
        "structure": 10.0,
        "dense": 4.0,
        "dense_overlap": 4.0,
        "overlap_bm25_table": 15.0,
        "overlap_bm25_struct": 10.0,
        "triple_overlap": 6.0,
        "statement_target": 10.0,
        "note_target": 15.0,
        "text_parsed_table": 12.0,
    },
}

# Default weights (backward-compatible with existing behavior)
DEFAULT_WEIGHTS = CHANNEL_WEIGHTS["numeric"]


# ── Heuristic keyword patterns for classification ────────────────────────────

_NUMERIC_KEYWORDS = [
    'how much', 'how many', 'what is the', 'what was the', 'what were the',
    'total', 'amount', 'value of', 'balance of', 'sum of',
    'calculate', 'compute', 'what percentage', 'what fraction',
    'what is.*revenue', 'what is.*income', 'what is.*profit',
    'what is.*margin', 'what is.*asset', 'what is.*debt',
    'what is.*eps', 'what is.*ebitda', 'what is.*capex',
    r'\bworking capital\b', r'\bcurrent ratio\b', r'\bquick ratio\b',
    r'\broa\b', r'\broe\b', r'\broic\b', r'\bfcf\b',
    r'\bdiluted\b.*\beps\b', r'\bearnings per share\b',
]

_TREND_KEYWORDS = [
    'trend', 'change', 'growth', 'decline', 'increase', 'decrease',
    'year.over.year', 'yoy', 'y/y', 'qoq', 'q/q',
    'compared to', 'versus', 'vs', 'historically',
    'improving', 'deteriorating', 'consistent',
    'fluctuat', 'volatil',
    'growth rate', 'what drove', 'why did', 'driven by',
    'prior year', 'prior period', 'previous year',
    'from.*to.*\\d{4}', r'\d{4}\s*(vs|versus|compared)\s*\d{4}',
    'between fy', 'between fiscal',
]

_MDA_KEYWORDS = [
    "management's discussion", 'management discussion',
    'results of operations', 'critical accounting',
    'risk factor', 'liquidity and capital',
    'off.balance.sheet', 'contractual obligation',
    'explain', 'describe', 'discuss', 'overview',
    'strategy', 'outlook', 'guidance', 'forecast',
    'what are the key', 'what are the major', 'what are the primary',
    'what factors', 'what challenges',
]

_DEFINITION_KEYWORDS = [
    'what is', 'what does.*mean', 'define', 'definition of',
    'what type of', 'what kind of', 'what category',
    'how is.*calculated', 'how is.*defined',
    'what accounting', 'what method',
]

_REGULATORY_KEYWORDS = [
    'risk', 'legal', 'litigation', 'regulatory', 'compliance',
    'lawsuit', 'contingent', 'investigation', 'proceeding',
    'material weakness', 'internal control', 'audit',
    'SEC', 'GAAP', 'FASB', 'ASC',
    'does.*mention', 'does.*report', 'has.*disclosed',
    'any.*ongoing', 'any.*pending',
]

_FACTUAL_KEYWORDS = [
    'when was', 'when did', 'where is', 'who is', 'who are',
    'name of', 'filing date', 'fiscal year end',
    'headquartered', 'incorporated', 'ticker',
    'how many stores', 'how many employees', 'number of',
    'which country', 'which state', 'which segment',
    'what product', 'what service', 'what industry',
]


def classify_query(query: str) -> dict:
    """
    Classify a financial query into a type and return optimal channel weights.

    Returns:
        {
            "type": str,         # numeric, trend, mda, definition, regulatory, factual
            "confidence": float, # 0.0-1.0
            "weights": dict,     # channel weight profile
            "flags": list,       # special handling flags
        }
    """
    query_lower = query.lower().strip()
    scores = {
        "numeric": 0.0,
        "trend": 0.0,
        "mda": 0.0,
        "definition": 0.0,
        "regulatory": 0.0,
        "factual": 0.0,
    }

    # Score each category by keyword matches
    for kw in _NUMERIC_KEYWORDS:
        if re.search(kw, query_lower):
            scores["numeric"] += 1.0

    for kw in _TREND_KEYWORDS:
        if re.search(kw, query_lower):
            scores["trend"] += 1.0

    for kw in _MDA_KEYWORDS:
        if re.search(kw, query_lower):
            scores["mda"] += 1.0

    for kw in _DEFINITION_KEYWORDS:
        if re.search(kw, query_lower):
            scores["definition"] += 1.0

    for kw in _REGULATORY_KEYWORDS:
        if re.search(kw, query_lower):
            scores["regulatory"] += 1.0

    for kw in _FACTUAL_KEYWORDS:
        if re.search(kw, query_lower):
            scores["factual"] += 1.0

    # Boost numeric if query contains dollar/percentage references
    if re.search(r'\$[\d,]+|\d+%|\bfy\d{2,4}\b', query_lower):
        scores["numeric"] += 1.5

    # Boost trend if query mentions multiple years
    year_mentions = re.findall(r'\b20\d{2}\b|\bfy\d{2,4}\b', query_lower)
    if len(year_mentions) >= 2:
        scores["trend"] += 2.0

    # Boost factual for "who/when/where" questions without financial terms
    if re.match(r'^(who|when|where|which)\b', query_lower):
        scores["factual"] += 1.0

    # Find the winning type
    max_score = max(scores.values())
    if max_score == 0:
        # Default to numeric for financial documents
        query_type = "numeric"
        confidence = 0.5
    else:
        query_type = max(scores, key=scores.get)
        # Confidence based on margin over second-best
        sorted_scores = sorted(scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        confidence = min(0.5 + margin * 0.15, 0.95)

    # Special handling flags
    flags = []
    if scores["trend"] > 0 and query_type == "numeric":
        flags.append("temporal_grounding")
    if re.search(r'\btable\b|\bschedule\b|\bexhibit\b', query_lower):
        flags.append("table_priority")
    if re.search(r'\bnote\s*\d+\b', query_lower):
        flags.append("note_reference")
    if re.search(r'\bsegment\b|\bgeograph', query_lower):
        flags.append("segment_data")
    if len(year_mentions) >= 2:
        flags.append("multi_year")

    weights = CHANNEL_WEIGHTS.get(query_type, DEFAULT_WEIGHTS).copy()

    # Apply flag-based weight adjustments
    if "table_priority" in flags:
        weights["table"] = max(weights["table"], 20.0)
        weights["text_parsed_table"] = max(weights["text_parsed_table"], 18.0)
    if "note_reference" in flags:
        weights["note_target"] = max(weights["note_target"], 20.0)
    if "segment_data" in flags:
        weights["structure"] = max(weights["structure"], 15.0)

    return {
        "type": query_type,
        "confidence": round(confidence, 3),
        "weights": weights,
        "flags": flags,
    }
