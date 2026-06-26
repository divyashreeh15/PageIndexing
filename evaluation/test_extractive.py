"""Test extractive summaries on 3M_2022_10K MD&A section (pages 19-41).
Then run one hard question with summaries enabled."""
import json, sys, os, time
sys.path.insert(0, '.')

from pageindexing.page_summaries import generate_extractive_summaries, format_tree_with_summaries, save_summaries
from pageindexing.retriever import query_document, _flatten_tree
from pageindexing.bm25_index import BM25Index

RESULTS_DIR = 'results'
doc_name = '3M_2022_10K'

# Load extraction data
extraction = json.load(open(f'{RESULTS_DIR}/{doc_name}_tables.json', encoding='utf-8'))
tree_data = json.load(open(f'{RESULTS_DIR}/{doc_name}_structure.json', encoding='utf-8'))
tree = tree_data if isinstance(tree_data, list) else tree_data.get('structure', [tree_data])
bm25 = BM25Index.load(f'{RESULTS_DIR}/{doc_name}_bm25.json')

# Step 1: Generate extractive summaries (zero cost)
print("=== Generating extractive summaries (zero LLM cost) ===")
t0 = time.time()
summaries = generate_extractive_summaries(extraction)
print(f"  Generated {len(summaries)} summaries in {time.time()-t0:.2f}s")

# Show MD&A pages (19-41) — these contain our GT pages 24 and 26
print("\n=== MD&A Section (pages 19-41) summaries ===")
for p in range(19, 42):
    s = summaries.get(p, "(no summary)")
    marker = " <<<< GT" if p in (24, 26) else ""
    print(f"  p{p}: {s}{marker}")

# Save summaries
summary_path = f'{RESULTS_DIR}/{doc_name}_summaries.json'
save_summaries(summaries, summary_path)

# Show what the tree looks like with summaries
print("\n=== Enhanced tree outline (MD&A section) ===")
enhanced = format_tree_with_summaries(tree, summaries)
# Just show the MD&A part
for line in enhanced.split('\n'):
    if 'Item 7' in line or ('p' in line and any(f'p{i}:' in line for i in range(19, 42))):
        print(line)

# Step 2: Test hard question Q3 (GT=25, "which segment dragged down growth")
print("\n\n=== Testing: 'Which segment dragged down growth?' (GT=page 25) ===")
question = "If we exclude the impact of M&A, which segment has dragged down 3M's overall growth in 2022?"

t0 = time.time()
result = query_document(
    question=question,
    tree_structure=tree,
    extraction_result=extraction,
    bm25_index=bm25,
    model='gemini/gemini-2.5-flash',
    skip_answer=True,
    page_summaries=summaries,
)
elapsed = time.time() - t0

GT_PAGE = 25
top5 = result['retrieval_details']['page_rankings'][:5]
hit = 1 if GT_PAGE in top5 else 0
mrr = 0
for rank, p in enumerate(top5, 1):
    if p == GT_PAGE:
        mrr = 1.0 / rank
        break

print(f"\n  Top-5: {top5}")
print(f"  HIT={'YES' if hit else 'NO'}  MRR={mrr:.2f}  ({elapsed:.1f}s)")

# Also test the operating margin question (GT=27)
print("\n\n=== Testing: 'What drove operating margin change?' (GT=page 27) ===")
question2 = "What drove operating margin change as of FY2022 for 3M? If operating margin is not a useful metric for a company, then state that and explain why."

t0 = time.time()
result2 = query_document(
    question=question2,
    tree_structure=tree,
    extraction_result=extraction,
    bm25_index=bm25,
    model='gemini/gemini-2.5-flash',
    skip_answer=True,
    page_summaries=summaries,
)
elapsed2 = time.time() - t0

GT_PAGE2 = 27
top5_2 = result2['retrieval_details']['page_rankings'][:5]
hit2 = 1 if GT_PAGE2 in top5_2 else 0
mrr2 = 0
for rank, p in enumerate(top5_2, 1):
    if p == GT_PAGE2:
        mrr2 = 1.0 / rank
        break

print(f"\n  Top-5: {top5_2}")
print(f"  HIT={'YES' if hit2 else 'NO'}  MRR={mrr2:.2f}  ({elapsed2:.1f}s)")

# Structure tree details
struct_pages = result2['retrieval_details'].get('structure_pages', [])
print(f"  Structure tree selected: {struct_pages}")
