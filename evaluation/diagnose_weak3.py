"""
Deep retrieval diagnosis for the 3 weak batch-1 answers.

1. financebench_id_03069 (AMD D&A margin) — pages 56,60 retrieved but LLM can't find D&A
2. financebench_id_01028 (AMEX geographies) — GT page 155 not in any channel
3. financebench_id_01964 (AMEX largest liability) — GT page 98 in structure but dropped
"""
import json, sys, os
sys.path.insert(0, '.')

from evaluation.run_financebench import load_indexes
from pageindexing.bm25_index import BM25Index
from pageindexing.table_extractor import search_tables
from pageindexing.retriever import structure_tree_retrieve, _get_page_with_tables, _detect_statement_pages

cases = [
    {
        "id": "financebench_id_03069",
        "doc": "AMD_2015_10K",
        "question": "According to the details clearly outlined within the P&L statement and the statement of cash flows, what is the FY2015 depreciation and amortization (D&A from cash flow statement) % margin for AMD?",
        "gt_pages": [56, 60],
        "issue": "LLM reasoning failure - pages retrieved but D&A not found"
    },
    {
        "id": "financebench_id_01028",
        "doc": "AMERICANEXPRESS_2022_10K",
        "question": "What are the geographies that American Express primarily operates in as of 2022?",
        "gt_pages": [155],
        "issue": "Retrieval gap - GT page not found by any channel"
    },
    {
        "id": "financebench_id_01964",
        "doc": "AMERICANEXPRESS_2022_10K",
        "question": "What was the largest liability in American Express's Balance Sheet in 2022?",
        "gt_pages": [98],
        "issue": "Fusion gap - structure found page but dropped from top-5"
    },
]

for case in cases:
    doc = case["doc"]
    question = case["question"]
    gt_pages = case["gt_pages"]

    print(f"\n{'='*80}")
    print(f"CASE: {case['id']}")
    print(f"DOC: {doc}")
    print(f"QUESTION: {question[:100]}")
    print(f"GT PAGES: {gt_pages}")
    print(f"KNOWN ISSUE: {case['issue']}")
    print(f"{'='*80}")

    indexes = load_indexes(doc)
    if not indexes:
        print(f"  ERROR: Index not found for {doc}")
        continue

    # 1. BM25 search
    bm25 = indexes["bm25"]
    bm25_results = bm25.search(question, top_k=20)
    bm25_pages = [r["page_num"] for r in bm25_results]
    bm25_scores = {r["page_num"]: round(r["score"], 2) for r in bm25_results}
    print(f"\n  BM25 top-20: {bm25_pages}")
    for gp in gt_pages:
        if gp in bm25_scores:
            rank = bm25_pages.index(gp) + 1
            print(f"    GT page {gp}: FOUND at rank {rank}, score={bm25_scores[gp]}")
        else:
            print(f"    GT page {gp}: MISSING from BM25 top-20")

    # 2. Table search
    table_registry = indexes["extraction"].get("table_registry", [])
    matched_tables = search_tables(table_registry, question)
    table_pages = list(set(t["page_num"] for t in matched_tables[:10]))
    print(f"\n  Table search ({len(matched_tables)} matches): pages {table_pages[:10]}")
    for gp in gt_pages:
        if gp in table_pages:
            print(f"    GT page {gp}: FOUND in table results")
        else:
            print(f"    GT page {gp}: MISSING from table results")
            # Check if there are ANY tables on the GT page
            gt_tables = [t for t in table_registry if t["page_num"] == gp]
            if gt_tables:
                print(f"      (BUT page {gp} HAS {len(gt_tables)} tables in registry)")
                for t in gt_tables[:2]:
                    print(f"        Table headers: {t.get('headers', [])[:5]}")
                    if t.get('rows'):
                        row_labels = [str(r[0])[:40] for r in t['rows'][:3] if r and r[0]]
                        print(f"        First row labels: {row_labels}")
            else:
                print(f"      (Page {gp} has NO tables in registry)")

    # 3. Check what's actually on the GT pages
    print(f"\n  GT PAGE CONTENT PREVIEW:")
    for gp in gt_pages:
        content = _get_page_with_tables(indexes["extraction"], gp)
        if content:
            # Show first 500 chars
            preview = content[:500].replace('\n', ' | ')
            print(f"    Page {gp} ({len(content)} chars): {preview[:300]}")
        else:
            print(f"    Page {gp}: NO CONTENT FOUND")

    # 4. Statement page detection
    stmt_pages = _detect_statement_pages(indexes["extraction"])
    print(f"\n  Detected statement pages:")
    for stmt_type, pages in stmt_pages.items():
        if pages:
            print(f"    {stmt_type}: {sorted(pages)}")

    print()
