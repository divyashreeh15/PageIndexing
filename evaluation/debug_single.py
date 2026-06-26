"""Reproduce a single failed question to see the raw LLM response."""
import sys
sys.path.insert(0, '.')

from evaluation.run_financebench import load_indexes
from pageindexing.retriever import query_document
from pageindexing.llm import llm_completion
from pageindexing.utils import extract_json

# Use a simple test question from the failures
MODEL = "gemini/gemini-2.5-flash"
DOC = "ADOBE_2022_10K"

indexes = load_indexes(DOC)
if indexes is None:
    print("ERROR: Index not found for", DOC)
    sys.exit(1)

question = "Does Adobe have an improving operating margin profile as of FY2022? If operating margin is not a useful metric for a company like this, then state that and explain why."

print(f"Question: {question}")
print(f"Model: {MODEL}")
print(f"Index loaded: structure={len(indexes['structure'])} nodes")
print()

# Run retrieval only first to see what pages we get
result = query_document(
    question=question,
    tree_structure=indexes['structure'],
    extraction_result=indexes['extraction'],
    bm25_index=indexes['bm25'],
    model=MODEL,
    use_cross_encoder=False,
    skip_answer=False,
)

print(f"\n=== RESULT ===")
print(f"Answer: {repr(result.get('answer', ''))[:300]}")
print(f"Confidence: {result.get('confidence')}")
print(f"Source pages: {result.get('source_pages')}")
print(f"Key figures: {result.get('key_figures')}")
