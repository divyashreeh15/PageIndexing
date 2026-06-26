"""
Intelligent Score Fusion — query-aware multi-channel score aggregation.

Replaces the ad-hoc rank-decay fusion with:
1. Per-channel score normalization (BM25 0-∞ → [0,1], cosine already [0,1])
2. Query-type-specific channel weights (from QueryRouter)
3. Multi-channel agreement bonuses
4. Confidence calibration

Compatible with existing retriever — just call fuse_scores() with raw results.
"""

import math
import logging
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)


def _sigmoid_normalize(scores: list[tuple[int, float]], temperature: float = 5.0) -> list[tuple[int, float]]:
    """
    Normalize unbounded scores (like BM25) to [0, 1] using sigmoid.
    Temperature controls the spread — higher = more spread.
    """
    if not scores:
        return []
    max_score = max(s for _, s in scores) if scores else 1.0
    if max_score == 0:
        return [(p, 0.0) for p, _ in scores]
    return [
        (page, 1.0 / (1.0 + math.exp(-(score / max_score) * temperature)))
        for page, score in scores
    ]


def _minmax_normalize(scores: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """Min-max normalization to [0, 1]."""
    if not scores:
        return []
    values = [s for _, s in scores]
    min_v = min(values)
    max_v = max(values)
    range_v = max_v - min_v
    if range_v == 0:
        return [(p, 1.0) for p, _ in scores]
    return [(p, (s - min_v) / range_v) for p, s in scores]


def _rank_normalize(scores: list[tuple[int, float]], decay: float = 0.8) -> list[tuple[int, float]]:
    """Rank-based normalization with exponential decay. Rank 1 = 1.0."""
    if not scores:
        return []
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return [(p, decay ** rank) for rank, (p, _) in enumerate(sorted_scores)]


def fuse_scores(
    bm25_results: list[dict],
    table_results: list[dict],
    structure_pages: list[int],
    dense_results: list[dict],
    weights: dict,
    query_type: str = "numeric",
) -> dict[int, float]:
    """
    Intelligent multi-channel score fusion with normalization.

    Args:
        bm25_results: [{"page_num": int, "score": float}, ...]
        table_results: [{"page_num": int, ...}, ...]  (matched tables)
        structure_pages: [int, ...]  (ordered by LLM relevance)
        dense_results: [{"page_num": int, "score": float}, ...]
        weights: channel weight dict from QueryRouter
        query_type: classified query type

    Returns:
        dict mapping page_num → fused score
    """
    page_scores = defaultdict(float)
    page_channels = defaultdict(set)  # track which channels contributed

    # ── Extract weight values ──────────────────────────────────────────
    w_bm25 = weights.get('bm25', 2.0)
    w_bm25_rank1 = weights.get('bm25_rank1', 25.0)
    w_bm25_confidence = weights.get('bm25_confidence', 15.0)
    w_table = weights.get('table', 15.0)
    w_structure = weights.get('structure', 8.0)
    w_dense = weights.get('dense', 5.0)
    w_dense_overlap = weights.get('dense_overlap', 4.0)
    w_overlap_bm25_table = weights.get('overlap_bm25_table', 15.0)
    w_overlap_bm25_struct = weights.get('overlap_bm25_struct', 8.0)
    w_triple_overlap = weights.get('triple_overlap', 5.0)

    # ── Channel 1: BM25 (normalized + weighted) ──────────────────────────
    bm25_pages = []
    bm25_scores_raw = {}
    if bm25_results:
        bm25_tuples = [(r["page_num"], r["score"]) for r in bm25_results]
        bm25_normalized = _sigmoid_normalize(bm25_tuples, temperature=6.0)

        for page, norm_score in bm25_normalized:
            contribution = norm_score * w_bm25 * 20.0  # scale to match existing magnitudes
            page_scores[page] += contribution
            page_channels[page].add("bm25")
            bm25_pages.append(page)
            bm25_scores_raw[page] = dict(bm25_tuples).get(page, 0)

        # BM25 rank-1 boost
        if bm25_tuples:
            page_scores[bm25_tuples[0][0]] += w_bm25_rank1
            # Confidence boost: large gap between #1 and #2
            if len(bm25_tuples) >= 2:
                top_score = bm25_tuples[0][1]
                second_score = bm25_tuples[1][1]
                if second_score > 0 and (top_score / second_score) > 1.15:
                    page_scores[bm25_tuples[0][0]] += w_bm25_confidence

    # ── Channel 2: Table matches (rank-decayed) ──────────────────────────
    table_pages = []
    for rank, table in enumerate(table_results[:8]):
        page = table["page_num"]
        table_boost = max(w_table - rank * 1.5, 2.0)
        page_scores[page] += table_boost
        page_channels[page].add("table")
        if page not in table_pages:
            table_pages.append(page)

    # ── Channel 3: Structure tree (rank-decayed) ─────────────────────────
    for rank_idx, page in enumerate(structure_pages):
        structure_score = max(w_structure - rank_idx * 0.8, 1.0)
        page_scores[page] += structure_score
        page_channels[page].add("structure")

    # ── Channel 4: Dense semantic (cosine-weighted) ──────────────────────
    dense_pages = []
    if dense_results:
        for rank_idx, r in enumerate(dense_results):
            page = r["page_num"]
            # Cosine similarity already [0,1], weight by rank decay
            dense_score = max(w_dense - rank_idx * 0.4, 0.5)
            # Also scale by actual cosine score for quality signal
            cosine = r.get("score", 0.5)
            page_scores[page] += dense_score * (0.5 + cosine)
            page_channels[page].add("dense")
            dense_pages.append(page)

    # ── Agreement bonuses ────────────────────────────────────────────────
    bm25_set = set(bm25_pages)
    table_set = set(table_pages)
    structure_set = set(structure_pages)
    dense_set = set(dense_pages)

    # BM25 + Table overlap
    for page in bm25_set & table_set:
        page_scores[page] += w_overlap_bm25_table

    # BM25 + Structure overlap
    for page in bm25_set & structure_set:
        page_scores[page] += w_overlap_bm25_struct

    # Dense + BM25 agreement
    for page in dense_set & bm25_set:
        page_scores[page] += w_dense_overlap

    # Triple overlap (BM25 + table + structure)
    for page in bm25_set & table_set & structure_set:
        page_scores[page] += w_triple_overlap

    # Four-channel agreement (strongest signal)
    for page in bm25_set & table_set & structure_set & dense_set:
        page_scores[page] += w_triple_overlap * 1.5

    # ── Multi-channel agreement scaling ──────────────────────────────────
    # Pages hit by 3+ channels get an extra proportional boost
    for page, channels in page_channels.items():
        n_channels = len(channels)
        if n_channels >= 3:
            page_scores[page] *= 1.12  # 12% boost for 3+ channel agreement
        elif n_channels >= 2:
            page_scores[page] *= 1.05  # 5% boost for 2 channels

    return dict(page_scores)


def compute_confidence(
    page_scores: dict[int, float],
    page_channels: dict[int, set],
    query_type: str,
    top_page: int,
) -> float:
    """
    Compute a calibrated confidence score for the top retrieval result.

    Based on:
    - Score magnitude (higher = more confident)
    - Channel agreement (more channels = more confident)
    - Score gap (larger gap to #2 = more confident)
    - Query type (numeric has stricter threshold)
    """
    if not page_scores:
        return 0.0

    sorted_pages = sorted(page_scores.items(), key=lambda x: x[1], reverse=True)
    top_score = sorted_pages[0][1]
    second_score = sorted_pages[1][1] if len(sorted_pages) > 1 else 0.0

    # Base confidence from normalized score
    base = min(top_score / 100.0, 0.9)

    # Gap bonus
    if second_score > 0:
        gap_ratio = (top_score - second_score) / top_score
        gap_bonus = gap_ratio * 0.15
    else:
        gap_bonus = 0.1

    # Channel agreement bonus
    n_channels = len(page_channels.get(top_page, set()))
    channel_bonus = (n_channels - 1) * 0.08

    # Query type adjustment (stricter for numeric)
    type_adj = {
        "numeric": -0.05,
        "trend": -0.03,
        "mda": 0.0,
        "definition": 0.05,
        "regulatory": -0.02,
        "factual": 0.03,
    }.get(query_type, 0.0)

    confidence = base + gap_bonus + channel_bonus + type_adj
    return max(min(confidence, 0.95), 0.1)
