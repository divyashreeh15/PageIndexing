"""
Compute paper-aligned metrics from existing evaluation results.

Computes MRR@5, Recall@5 (Paper §3.4.1), confidence distributions,
latency stats, and per-complexity breakdowns from results.json.

Usage:
    python evaluation/compute_metrics.py
    python evaluation/compute_metrics.py --day 1
"""

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(ROOT, "evaluation", "results.json")


def compute_mrr_recall(results, k=5):
    """
    Compute MRR@k and Recall@k (Paper §3.4.1).

    MRR@k = (1/|Q|) * sum(1/rank_i) for rank of first relevant page in top-k
    Recall@k = fraction of ground truth pages found in top-k
    """
    mrr_scores = []
    recall_scores = []

    for r in results:
        gt_pages = r.get("ground_truth_pages", [])

        # Handle cross-doc ground truth: flatten {doc: [pages]} to flat list
        if isinstance(gt_pages, dict):
            gt_flat = []
            for pages in gt_pages.values():
                gt_flat.extend(pages)
            gt_pages = gt_flat

        if not gt_pages:
            continue

        # Use reranked_top5 if available (final pipeline output), else page_rankings, else fused_pages
        rd = r.get("retrieval_details", {})
        ranked = rd.get("reranked_top5", [])
        if not ranked:
            ranked = rd.get("page_rankings", [])
        if not ranked:
            ranked = rd.get("fused_pages", [])
        if not ranked:
            ranked = r.get("source_pages", [])
        if not ranked:
            continue

        top_k = ranked[:k]

        # MRR: reciprocal rank of first relevant page
        rr = 0.0
        for rank_idx, page in enumerate(top_k):
            if page in gt_pages:
                rr = 1.0 / (rank_idx + 1)
                break
        mrr_scores.append(rr)

        # Recall: fraction of GT pages in top-k
        gt_set = set(gt_pages)
        found = len(gt_set & set(top_k))
        recall_scores.append(found / len(gt_set) if gt_set else 0.0)

    if not mrr_scores:
        return None, None, 0

    mrr = sum(mrr_scores) / len(mrr_scores)
    recall = sum(recall_scores) / len(recall_scores)
    return round(mrr, 4), round(recall, 4), len(mrr_scores)


def compute_channel_mrr(results, channel_key, k=5):
    """Compute MRR@k for a specific channel's pages only."""
    mrr_scores = []
    for r in results:
        gt_pages = r.get("ground_truth_pages", [])
        if isinstance(gt_pages, dict):
            gt_flat = []
            for pages in gt_pages.values():
                gt_flat.extend(pages)
            gt_pages = gt_flat
        if not gt_pages:
            continue
        rd = r.get("retrieval_details", {})
        ch_pages = rd.get(channel_key, [])
        if not ch_pages:
            continue
        top_k = ch_pages[:k]
        rr = 0.0
        for rank_idx, page in enumerate(top_k):
            if page in gt_pages:
                rr = 1.0 / (rank_idx + 1)
                break
        mrr_scores.append(rr)
    if not mrr_scores:
        return None, 0
    return round(sum(mrr_scores) / len(mrr_scores), 4), len(mrr_scores)


def main():
    parser = argparse.ArgumentParser(description="Compute paper-aligned metrics")
    parser.add_argument("--day", default=None, help="Specific day or 'all'")
    args = parser.parse_args()

    if not os.path.isfile(RESULTS_PATH):
        print("No results.json found. Run evaluation first.")
        return

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    runs = data.get("runs", [])
    if not runs:
        print("No evaluation runs found.")
        return

    if args.day and args.day != "all":
        runs = [r for r in runs if r["day"] == int(args.day)]

    # Collect all single-doc results
    all_single = []
    all_cross = []
    for run in runs:
        all_single.extend(run.get("single_doc_results", []))
        all_cross.extend(run.get("cross_doc_results", []))

    all_results = all_single + all_cross

    print(f"\n{'='*70}")
    print(f"  PAPER-ALIGNED METRICS DASHBOARD")
    print(f"  Days: {len(runs)}, Questions: {len(all_results)}")
    print(f"{'='*70}")

    # ── 1. Retrieval Metrics (§3.4.1) ────────────────────────────────
    print(f"\n  ── Retrieval Metrics (Paper §3.4.1) ──")

    mrr, recall, n = compute_mrr_recall(all_single)
    print(f"  Single-doc (BM25 + Structure + Tables + Reranking):")
    print(f"    MRR@5:    {mrr if mrr is not None else 'N/A'}")
    print(f"    Recall@5: {recall if recall is not None else 'N/A'}")
    print(f"    Evaluated on: {n} questions")

    mrr_c, recall_c, n_c = compute_mrr_recall(all_cross)
    print(f"  Cross-doc:")
    print(f"    MRR@5:    {mrr_c if mrr_c is not None else 'N/A'}")
    print(f"    Recall@5: {recall_c if recall_c is not None else 'N/A'}")
    print(f"    Evaluated on: {n_c} questions")

    mrr_all, recall_all, n_all = compute_mrr_recall(all_results)
    print(f"  Overall (all questions):")
    print(f"    MRR@5:    {mrr_all if mrr_all is not None else 'N/A'}")
    print(f"    Recall@5: {recall_all if recall_all is not None else 'N/A'}")
    print(f"    Evaluated on: {n_all} questions")

    # Per-channel MRR
    print(f"\n  Per-Channel MRR@5:")
    for ch_name, ch_key in [("BM25", "bm25_pages"), ("Structure", "structure_pages"),
                             ("Tables", "table_pages"), ("Reranked", "reranked_top5")]:
        ch_mrr, ch_n = compute_channel_mrr(all_results, ch_key)
        print(f"    {ch_name:12s}: {ch_mrr if ch_mrr is not None else 'N/A':>8} ({ch_n} evaluated)")

    # ── 2. Confidence Distribution ───────────────────────────────────
    print(f"\n  ── Answer Quality ──")
    confidences = [r.get("confidence", "unknown") for r in all_results]
    total = len(confidences)
    for level in ["high", "medium", "low", "unknown"]:
        count = confidences.count(level)
        pct = round(count / total * 100, 1) if total else 0
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"    {level:8s}: {count:3d}/{total} ({pct:5.1f}%) {bar}")

    # ── 3. Latency ──────────────────────────────────────────────────
    print(f"\n  ── Latency (seconds) ──")
    single_lats = [r["latency_sec"] for r in all_single if "latency_sec" in r]
    cross_lats = [r["latency_sec"] for r in all_cross if "latency_sec" in r]
    all_lats = single_lats + cross_lats

    if all_lats:
        print(f"    Overall avg:    {sum(all_lats)/len(all_lats):.2f}s")
        print(f"    Single-doc avg: {sum(single_lats)/len(single_lats):.2f}s" if single_lats else "")
        print(f"    Cross-doc avg:  {sum(cross_lats)/len(cross_lats):.2f}s" if cross_lats else "")
        print(f"    Min / Max:      {min(all_lats):.2f}s / {max(all_lats):.2f}s")

    # ── 4. Per-Complexity Breakdown (§3.1.2) ─────────────────────────
    print(f"\n  ── Complexity Breakdown (Paper §3.1.2) ──")
    complexity_stats = defaultdict(lambda: {"total": 0, "high": 0, "lats": []})
    for r in all_results:
        comp = r.get("complexity", "unknown")
        complexity_stats[comp]["total"] += 1
        if r.get("confidence") == "high":
            complexity_stats[comp]["high"] += 1
        if "latency_sec" in r:
            complexity_stats[comp]["lats"].append(r["latency_sec"])

    print(f"    {'Complexity':<12s}  {'Count':>6s}  {'High%':>6s}  {'Avg Lat':>8s}")
    print(f"    {'-'*36}")
    for comp in ["single_hop", "multi_hop", "summary", "unknown"]:
        if comp in complexity_stats:
            s = complexity_stats[comp]
            high_pct = round(s["high"] / s["total"] * 100, 1) if s["total"] else 0
            avg_lat = round(sum(s["lats"]) / len(s["lats"]), 2) if s["lats"] else 0
            print(f"    {comp:<12s}  {s['total']:>6d}  {high_pct:>5.1f}%  {avg_lat:>7.2f}s")

    # ── 5. Channel Usage ─────────────────────────────────────────────
    print(f"\n  ── Channel Usage (single-doc only) ──")
    ch_counts = defaultdict(int)
    for r in all_single:
        rd = r.get("retrieval_details", {})
        if rd.get("bm25_pages"): ch_counts["BM25"] += 1
        if rd.get("structure_pages"): ch_counts["Structure"] += 1
        if rd.get("table_pages"): ch_counts["Tables"] += 1

    for ch in ["BM25", "Structure", "Tables"]:
        count = ch_counts.get(ch, 0)
        pct = round(count / len(all_single) * 100, 1) if all_single else 0
        print(f"    {ch:12s}: {count}/{len(all_single)} ({pct}%)")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    main()
