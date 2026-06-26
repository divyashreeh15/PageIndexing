"""
Grid search over fusion channel weights to maximize MRR@5 and Recall@5.

Uses existing indexed documents + ground truth pages from questions.json
to evaluate different weight configurations WITHOUT calling the LLM for
answer generation (retrieval-only evaluation → fast).

Usage:
    python evaluation/optimize_weights.py              # Full grid search
    python evaluation/optimize_weights.py --quick      # Reduced grid (faster)
    python evaluation/optimize_weights.py --top 10     # Show top-10 configs
"""

import argparse
import itertools
import json
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pageindexing.bm25_index import BM25Index
from pageindexing.table_extractor import search_tables, load_extraction
from pageindexing.retriever import (
    structure_tree_retrieve, cross_encoder_rerank, _is_numeric_query,
    _is_table_query, _get_page_with_tables,
)
from pageindexing.utils import ConfigLoader


EVAL_DIR = os.path.join(ROOT, "evaluation")
QUESTIONS_PATH = os.path.join(EVAL_DIR, "questions.json")
RESULTS_DIR = os.path.join(ROOT, "results")


def load_document(doc_name):
    """Load all index files for a document."""
    struct_path = os.path.join(RESULTS_DIR, f"{doc_name}_structure.json")
    tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
    bm25_path = os.path.join(RESULTS_DIR, f"{doc_name}_bm25.json")

    if not all(os.path.isfile(p) for p in [struct_path, tables_path, bm25_path]):
        return None

    with open(struct_path, "r") as f:
        doc_data = json.load(f)
    structure = doc_data.get("structure", doc_data)

    extraction = load_extraction(tables_path)
    bm25 = BM25Index.load(bm25_path)

    return {"structure": structure, "extraction": extraction, "bm25": bm25}


def retrieve_with_weights(question, doc_data, weights, use_cross_encoder=True):
    """
    Run retrieval-only (no LLM answer generation) with given fusion weights.
    Returns ranked page list.
    """
    bm25_index = doc_data["bm25"]
    extraction = doc_data["extraction"]
    structure = doc_data["structure"]

    # Channel 1: BM25
    bm25_results = bm25_index.search(question, top_k=10)
    bm25_pages = [r["page_num"] for r in bm25_results]
    bm25_scores = {r["page_num"]: r["score"] for r in bm25_results}

    # Channel 2: Table search
    table_registry = extraction.get("table_registry", [])
    matched_tables = search_tables(table_registry, question)
    table_pages = list(set(t["page_num"] for t in matched_tables[:5]))

    # Channel 3: Structure tree (cached per-question to avoid repeated LLM calls)
    # We skip structure tree LLM calls in grid search to keep it fast
    structure_pages = []

    # Fusion scoring
    page_scores = defaultdict(float)
    is_numeric = _is_numeric_query(question)
    is_table = _is_table_query(question)

    w = weights
    w_bm25 = w.get('bm25', 3.0 if is_numeric else 2.0)
    w_bm25_rank1 = w.get('bm25_rank1', 20.0)
    w_bm25_confidence = w.get('bm25_confidence', 15.0)
    w_table_base = w.get('table', 12.0 if is_table else 8.0)
    w_overlap = w.get('overlap_bm25_table', 10.0)
    w_text_parsed = w.get('text_parsed_table', 15.0 if is_table else 10.0)

    for page_num, score in bm25_scores.items():
        page_scores[page_num] += score * w_bm25

    if bm25_pages:
        page_scores[bm25_pages[0]] += w_bm25_rank1
        if len(bm25_pages) >= 2:
            top_s = bm25_scores.get(bm25_pages[0], 0)
            sec_s = bm25_scores.get(bm25_pages[1], 0)
            if sec_s > 0 and (top_s / sec_s) > 1.15:
                page_scores[bm25_pages[0]] += w_bm25_confidence

    for rank, table in enumerate(matched_tables[:8]):
        table_boost = max(w_table_base - rank * 1.5, 2.0)
        page_scores[table["page_num"]] += table_boost

    bm25_set = set(bm25_pages)
    table_set = set(table_pages)
    for p in bm25_set & table_set:
        page_scores[p] += w_overlap

    for page in extraction.get("pages", []):
        for tbl in page.get("tables", []):
            if tbl.get("source") == "text_parsed":
                page_scores[page["page_num"]] += w_text_parsed

    # Adjacent page context
    top_pages = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)[:5]
    for p in top_pages:
        for adj in [p - 1, p + 1]:
            if adj > 0 and adj not in page_scores:
                page_scores[adj] += 1.0

    ranked = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)

    # Cross-encoder reranking
    if use_cross_encoder and len(ranked) > 5:
        reranked = cross_encoder_rerank(question, ranked[:15], extraction, top_k=5)
        remaining = [p for p in ranked if p not in reranked[:5]]
        ranked = reranked[:5] + remaining

    return ranked


def evaluate_weights(questions, doc_cache, weights, use_cross_encoder=True):
    """Evaluate a weight config on all single-doc questions with ground truth."""
    mrr_scores = []
    recall_scores = []

    for q in questions:
        doc_name = q["target_doc"]
        if doc_name not in doc_cache:
            continue

        gt_pages = q.get("ground_truth_pages", [])
        if not gt_pages:
            continue
        gold_set = set(gt_pages)

        ranked = retrieve_with_weights(q["question"], doc_cache[doc_name], weights, use_cross_encoder)
        top5 = ranked[:5]

        # MRR@5
        rr = 0.0
        for i, page in enumerate(top5):
            if page in gold_set:
                rr = 1.0 / (i + 1)
                break
        mrr_scores.append(rr)

        # Recall@5
        found = len(gold_set & set(top5))
        recall_scores.append(found / len(gold_set))

    if not mrr_scores:
        return None

    return {
        "mrr5": sum(mrr_scores) / len(mrr_scores),
        "recall5": sum(recall_scores) / len(recall_scores),
        "n": len(mrr_scores),
    }


def main():
    parser = argparse.ArgumentParser(description="Grid search for optimal fusion weights")
    parser.add_argument("--quick", action="store_true", help="Reduced search grid")
    parser.add_argument("--top", type=int, default=15, help="Show top N configs")
    parser.add_argument("--no-cross-encoder", action="store_true", help="Skip cross-encoder")
    args = parser.parse_args()

    use_ce = not args.no_cross_encoder

    # Load all single-doc questions with ground truth
    with open(QUESTIONS_PATH, "r") as f:
        q_data = json.load(f)

    all_questions = []
    for day_key, day_data in q_data["days"].items():
        for q in day_data.get("single_doc", []):
            if q.get("ground_truth_pages"):
                all_questions.append(q)

    print(f"  Questions with ground truth: {len(all_questions)}")

    # Load documents
    doc_names = set(q["target_doc"] for q in all_questions)
    doc_cache = {}
    for name in doc_names:
        loaded = load_document(name)
        if loaded:
            doc_cache[name] = loaded
            print(f"  Loaded: {name}")
    print()

    # Warm up cross-encoder model
    if use_ce:
        print("  Loading cross-encoder model...")
        from pageindexing.retriever import _get_cross_encoder
        _get_cross_encoder()
        print("  Cross-encoder ready.\n")

    # Define search grid
    if args.quick:
        bm25_vals = [2.0, 3.0, 5.0]
        bm25_rank1_vals = [15.0, 20.0, 25.0]
        table_vals = [8.0, 12.0, 15.0]
        overlap_vals = [8.0, 10.0, 15.0]
    else:
        bm25_vals = [1.5, 2.0, 3.0, 4.0, 5.0]
        bm25_rank1_vals = [10.0, 15.0, 20.0, 25.0, 30.0]
        table_vals = [6.0, 8.0, 10.0, 12.0, 15.0, 20.0]
        overlap_vals = [5.0, 8.0, 10.0, 12.0, 15.0]

    configs = list(itertools.product(bm25_vals, bm25_rank1_vals, table_vals, overlap_vals))
    print(f"  Testing {len(configs)} weight configurations...\n")

    results = []
    best_mrr = 0
    start_time = time.time()

    for i, (bm25, bm25_r1, table, overlap) in enumerate(configs):
        weights = {
            'bm25': bm25,
            'bm25_rank1': bm25_r1,
            'bm25_confidence': 15.0,  # keep fixed
            'table': table,
            'overlap_bm25_table': overlap,
            'text_parsed_table': 15.0,  # keep fixed
        }

        metrics = evaluate_weights(all_questions, doc_cache, weights, use_ce)
        if metrics is None:
            continue

        results.append({
            'weights': weights,
            'mrr5': round(metrics['mrr5'], 4),
            'recall5': round(metrics['recall5'], 4),
            'combined': round(metrics['mrr5'] * 0.6 + metrics['recall5'] * 0.4, 4),
            'n': metrics['n'],
        })

        if metrics['mrr5'] > best_mrr:
            best_mrr = metrics['mrr5']
            elapsed = time.time() - start_time
            print(f"  [{i+1}/{len(configs)}] New best MRR@5={metrics['mrr5']:.4f} "
                  f"Recall@5={metrics['recall5']:.4f} "
                  f"(bm25={bm25}, rank1={bm25_r1}, table={table}, overlap={overlap}) "
                  f"[{elapsed:.0f}s]")

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            print(f"  [{i+1}/{len(configs)}] Progress... ({elapsed:.0f}s)")

    total_time = time.time() - start_time

    # Sort by combined score (weighted MRR + Recall)
    results.sort(key=lambda r: r['combined'], reverse=True)

    print(f"\n{'='*70}")
    print(f"  OPTIMIZATION RESULTS ({len(results)} configs, {total_time:.0f}s)")
    print(f"{'='*70}\n")

    print(f"  {'Rank':<5} {'MRR@5':<8} {'Recall@5':<10} {'Combined':<10} {'BM25':<6} {'Rank1':<7} {'Table':<7} {'Overlap':<8}")
    print(f"  {'-'*65}")

    for rank, r in enumerate(results[:args.top], 1):
        w = r['weights']
        print(f"  {rank:<5} {r['mrr5']:<8.4f} {r['recall5']:<10.4f} {r['combined']:<10.4f} "
              f"{w['bm25']:<6.1f} {w['bm25_rank1']:<7.1f} {w['table']:<7.1f} {w['overlap_bm25_table']:<8.1f}")

    # Save results
    output_path = os.path.join(EVAL_DIR, "weight_optimization.json")
    with open(output_path, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y%m%d_%H%M%S"),
            "questions_evaluated": len(all_questions),
            "configs_tested": len(results),
            "cross_encoder": use_ce,
            "duration_seconds": round(total_time, 1),
            "top_results": results[:30],
            "current_defaults": {
                'bm25': 3.0, 'bm25_rank1': 20.0, 'table': 12.0, 'overlap_bm25_table': 10.0
            },
        }, f, indent=2)

    print(f"\n  Results saved to {output_path}")

    # Compare best vs current defaults
    if results:
        best = results[0]
        defaults = {'bm25': 3.0, 'bm25_rank1': 20.0, 'bm25_confidence': 15.0,
                     'table': 12.0, 'overlap_bm25_table': 10.0, 'text_parsed_table': 15.0}
        default_metrics = evaluate_weights(all_questions, doc_cache, defaults, use_ce)
        if default_metrics:
            print(f"\n  Current defaults:  MRR@5={default_metrics['mrr5']:.4f}, Recall@5={default_metrics['recall5']:.4f}")
            print(f"  Best found:        MRR@5={best['mrr5']:.4f}, Recall@5={best['recall5']:.4f}")
            delta_mrr = best['mrr5'] - default_metrics['mrr5']
            delta_rec = best['recall5'] - default_metrics['recall5']
            print(f"  Improvement:       MRR@5 {'+' if delta_mrr >= 0 else ''}{delta_mrr:.4f}, "
                  f"Recall@5 {'+' if delta_rec >= 0 else ''}{delta_rec:.4f}")


if __name__ == "__main__":
    main()
