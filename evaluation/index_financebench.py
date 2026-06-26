"""
Batch-index all 84 FinanceBench documents.

Only builds structure tree + BM25 + table extraction (no graph/multimodal).
These are the 3 channels used by our retrieval pipeline.

Usage:
    python evaluation/index_financebench.py              # Index all missing
    python evaluation/index_financebench.py --limit 5    # Index first 5 only
    python evaluation/index_financebench.py --force      # Re-index all
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PDFS_DIR = os.path.join(ROOT, "documents", "pdfs")
RESULTS_DIR = os.path.join(ROOT, "results")
FB_DATA = os.path.join(ROOT, "evaluation", "financebench_open_source.jsonl")


def get_needed_docs():
    """Get list of unique doc_names from FinanceBench questions."""
    docs = set()
    with open(FB_DATA, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                q = json.loads(line)
                docs.add(q["doc_name"])
    return sorted(docs)


def is_indexed(doc_name):
    """Check if all 4 index files exist for a document."""
    for suffix in ["_structure.json", "_bm25.json", "_tables.json", "_dense.json"]:
        if not os.path.isfile(os.path.join(RESULTS_DIR, doc_name + suffix)):
            return False
    return True


def find_pdf(doc_name):
    """Find the PDF file for a doc_name, handling case variations."""
    # Direct match
    pdf_path = os.path.join(PDFS_DIR, doc_name + ".pdf")
    if os.path.isfile(pdf_path):
        return pdf_path
    # Case-insensitive search
    for f in os.listdir(PDFS_DIR):
        if f.lower() == (doc_name + ".pdf").lower():
            return os.path.join(PDFS_DIR, f)
    return None


def index_document(doc_name, pdf_path):
    """Index a single document: structure tree + tables + BM25 + dense (FAISS)."""
    from pageindexing.table_extractor import extract_tables_and_text, save_extraction
    from pageindexing.bm25_index import build_bm25_index
    from pageindexing.heuristic_tree import build_heuristic_tree
    from pageindexing.dense_index import build_dense_index

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Step 1: Extract tables and text
    print(f"    [1/3] Extracting tables and text...")
    extraction = extract_tables_and_text(pdf_path)
    extraction_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
    save_extraction(extraction, extraction_path)

    # Step 2: Build heuristic tree
    print(f"    [2/3] Building structure tree...")
    result = build_heuristic_tree(pdf_path)
    tree_path = os.path.join(RESULTS_DIR, f"{doc_name}_structure.json")
    with open(tree_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Step 3: Build BM25 index
    print(f"    [3/4] Building BM25 index...")
    tree_structure = result.get("structure", result)
    if not isinstance(tree_structure, list):
        tree_structure = [tree_structure]
    bm25 = build_bm25_index(extraction, tree_structure)
    bm25_path = os.path.join(RESULTS_DIR, f"{doc_name}_bm25.json")
    bm25.save(bm25_path)

    # Step 4: Build dense embedding index (FAISS)
    print(f"    [4/4] Building dense embedding index (FAISS)...")
    dense = build_dense_index(extraction)
    dense_path = os.path.join(RESULTS_DIR, f"{doc_name}_dense.json")
    dense.save(dense_path)

    return True


def main():
    parser = argparse.ArgumentParser(description="Index FinanceBench documents")
    parser.add_argument("--limit", type=int, help="Only index first N documents")
    parser.add_argument("--force", action="store_true", help="Re-index even if already done")
    args = parser.parse_args()

    docs = get_needed_docs()
    print(f"FinanceBench needs {len(docs)} documents\n")

    to_index = []
    for doc_name in docs:
        pdf_path = find_pdf(doc_name)
        if not pdf_path:
            print(f"  SKIP {doc_name} — PDF not found")
            continue
        if is_indexed(doc_name) and not args.force:
            continue
        to_index.append((doc_name, pdf_path))

    already = len(docs) - len(to_index)
    if already > 0 and not args.force:
        print(f"Already indexed: {already}")

    if args.limit:
        to_index = to_index[:args.limit]

    print(f"Will index: {len(to_index)} documents\n")

    successes, failures = 0, 0
    total_start = time.time()

    for i, (doc_name, pdf_path) in enumerate(to_index, 1):
        print(f"[{i}/{len(to_index)}] {doc_name}")
        start = time.time()
        try:
            index_document(doc_name, pdf_path)
            elapsed = time.time() - start
            print(f"    ✓ Done in {elapsed:.1f}s\n")
            successes += 1
        except Exception as e:
            elapsed = time.time() - start
            print(f"    ✗ FAILED in {elapsed:.1f}s: {e}\n")
            failures += 1

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  INDEXING COMPLETE")
    print(f"  Success: {successes}, Failed: {failures}")
    print(f"  Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
