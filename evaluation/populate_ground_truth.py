"""
Auto-populate ground_truth_pages in questions.json using BM25 + table search.

For each single-doc question, searches the indexed document and records
the top pages where the answer is most likely found. Uses the existing
BM25 index and table extractor — no LLM calls needed.

Usage:
    python evaluation/populate_ground_truth.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pageindexing.bm25_index import BM25Index
from pageindexing.table_extractor import search_tables

RESULTS_DIR = os.path.join(ROOT, "results")
QUESTIONS_PATH = os.path.join(ROOT, "evaluation", "questions.json")


def load_doc_indexes(doc_name):
    """Load BM25 and tables indexes for a document."""
    bm25_path = os.path.join(RESULTS_DIR, f"{doc_name}_bm25.json")
    tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")

    bm25 = BM25Index()
    if os.path.isfile(bm25_path):
        bm25.load(bm25_path)

    table_registry = []
    if os.path.isfile(tables_path):
        with open(tables_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            table_registry = data.get("table_registry", [])

    return bm25, table_registry


def find_ground_truth_pages(question, bm25, table_registry, top_k=5):
    """
    Find the most likely answer pages using BM25 + table search.
    Returns sorted list of top-k pages by combined score.
    """
    from collections import defaultdict
    page_scores = defaultdict(float)

    # BM25 search
    bm25_results = bm25.search(question, top_k=10)
    for r in bm25_results:
        page_scores[r["page_num"]] += r["score"] * 2.0

    # Table search
    matched_tables = search_tables(table_registry, question)
    for rank, t in enumerate(matched_tables[:8]):
        boost = max(12.0 - rank * 1.5, 2.0)
        page_scores[t["page_num"]] += boost

    # Overlap boost
    bm25_pages = set(r["page_num"] for r in bm25_results)
    table_pages = set(t["page_num"] for t in matched_tables[:5])
    for p in bm25_pages & table_pages:
        page_scores[p] += 10.0

    ranked = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)
    return sorted(ranked[:top_k])


def main():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # Cache loaded indexes
    doc_cache = {}

    total_updated = 0
    for day_key in sorted(questions["days"].keys()):
        day = questions["days"][day_key]

        # Single-doc questions
        for q in day["single_doc"]:
            doc_name = q["target_doc"]
            if doc_name not in doc_cache:
                print(f"  Loading indexes for {doc_name}...")
                doc_cache[doc_name] = load_doc_indexes(doc_name)

            bm25, table_registry = doc_cache[doc_name]
            gt_pages = find_ground_truth_pages(q["question"], bm25, table_registry)
            q["ground_truth_pages"] = gt_pages
            total_updated += 1
            print(f"  {q['id']}: pages={gt_pages}  ({q['question'][:60]}...)")

        # Cross-doc questions — find pages per document
        for q in day["cross_doc"]:
            gt_pages = {}
            for doc_name in q["target_docs"]:
                if doc_name not in doc_cache:
                    print(f"  Loading indexes for {doc_name}...")
                    doc_cache[doc_name] = load_doc_indexes(doc_name)

                bm25, table_registry = doc_cache[doc_name]
                pages = find_ground_truth_pages(q["question"], bm25, table_registry)
                gt_pages[doc_name] = pages

            q["ground_truth_pages"] = gt_pages
            total_updated += 1
            print(f"  {q['id']}: pages={gt_pages}  ({q['question'][:60]}...)")

    with open(QUESTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Updated {total_updated} questions with ground_truth_pages.")


if __name__ == "__main__":
    main()
