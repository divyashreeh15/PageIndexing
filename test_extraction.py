"""Quick test: table extraction + BM25 indexing (no LLM needed)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

from pageindexing.table_extractor import extract_tables_and_text, save_extraction
from pageindexing.bm25_index import build_bm25_index

print("=== Step 1: Table Extraction ===")
extraction = extract_tables_and_text("documents/VERIZON_2015_10K.pdf")

print(f"Pages: {len(extraction['pages'])}")
print(f"Tables found: {len(extraction['table_registry'])}")

# Show first few tables
for t in extraction["table_registry"][:3]:
    print(f"\n--- Table {t['table_id']} (page {t['page_num']}) ---")
    md = t["markdown"]
    print(md[:400] if len(md) > 400 else md)

print("\n=== Step 2: BM25 Index ===")
bm25 = build_bm25_index(extraction)

# Test searches
for query in ["total revenue 2015", "operating expenses", "net income", "EBITDA", "cash flow"]:
    results = bm25.search(query, top_k=3)
    pages = [(r["page_num"], round(r["score"], 2)) for r in results]
    print(f"  '{query}' -> {pages}")

os.makedirs("results", exist_ok=True)
save_extraction(extraction, "results/VERIZON_2015_10K_tables.json")
bm25.save("results/VERIZON_2015_10K_bm25.json")
print("\nDone! Indexes saved to results/")
