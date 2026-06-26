"""
Build FAISS dense indexes for all documents that have tables.json but no dense.json.
Does NOT re-extract — just loads existing _tables.json and runs the embedding step.

Usage:
    python evaluation/build_missing_dense.py           # Build all missing
    python evaluation/build_missing_dense.py --force   # Rebuild all
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESULTS_DIR = os.path.join(ROOT, "results")


def get_docs_needing_dense(force=False):
    """Find docs that have _tables.json but no _dense.json."""
    docs = []
    for f in sorted(os.listdir(RESULTS_DIR)):
        if not f.endswith("_tables.json"):
            continue
        doc_name = f.replace("_tables.json", "")
        dense_path = os.path.join(RESULTS_DIR, f"{doc_name}_dense.json")
        if force or not os.path.isfile(dense_path):
            docs.append(doc_name)
    return docs


def build_dense_for_doc(doc_name):
    """Load existing tables extraction and build FAISS dense index."""
    from pageindexing.dense_index import build_dense_index

    tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
    dense_path = os.path.join(RESULTS_DIR, f"{doc_name}_dense.json")

    with open(tables_path, "r", encoding="utf-8") as f:
        extraction = json.load(f)

    dense = build_dense_index(extraction)
    dense.save(dense_path)
    return len(dense.page_nums)


def main():
    parser = argparse.ArgumentParser(description="Build missing dense indexes")
    parser.add_argument("--force", action="store_true", help="Rebuild even if exists")
    args = parser.parse_args()

    docs = get_docs_needing_dense(force=args.force)
    print(f"Documents needing dense index: {len(docs)}")

    if not docs:
        print("All documents already have dense indexes.")
        return

    successes, failures = 0, 0
    total_start = time.time()

    for i, doc_name in enumerate(docs, 1):
        print(f"[{i}/{len(docs)}] {doc_name}...", end=" ", flush=True)
        t = time.time()
        try:
            n_pages = build_dense_for_doc(doc_name)
            elapsed = time.time() - t
            print(f"OK ({n_pages} vectors, {elapsed:.1f}s)")
            successes += 1
        except Exception as e:
            elapsed = time.time() - t
            print(f"FAILED ({elapsed:.1f}s): {e}")
            failures += 1

    total_elapsed = time.time() - total_start
    print(f"\nDone in {total_elapsed:.1f}s — {successes} succeeded, {failures} failed")


if __name__ == "__main__":
    main()
