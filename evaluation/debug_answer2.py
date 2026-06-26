"""Debug: run one real question and capture raw LLM answer response."""
import sys
import json
sys.path.insert(0, '.')

from pageindexing.utils import extract_json
from pageindexing.llm import llm_completion

# Monkey-patch extract_json to log raw input
original_extract = extract_json
def debug_extract(content):
    print("=== RAW ANSWER RESPONSE ===")
    print(repr(content[:2000]))
    print("===========================")
    result = original_extract(content)
    print("PARSED TYPE:", type(result))
    print("PARSED:", result)
    return result

import pageindexing.retriever as ret
# Patch extract_json in retriever module  
import pageindexing.utils as utils_mod
utils_mod.extract_json = debug_extract

# Re-import so retriever picks up the patched version
import importlib
importlib.reload(ret)
from pageindexing.retriever import query_document

# Load a real question
with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

# Find a question that failed
failing = [r for r in data['results'] if r.get('generated_answer') == 'Unable to parse answer.']
print(f"Found {len(failing)} failing questions")
q_id = failing[0]['financebench_id']
q_text = failing[0]['question']
doc = failing[0]['doc_name']
print(f"Testing: {q_id} - {doc}")
print(f"Q: {q_text[:100]}")
print()

# Load index for this doc
from evaluation.run_financebench import load_indexes
indexes = load_indexes(doc)
if indexes is None:
    print("Index not found!")
    sys.exit(1)

result = query_document(
    question=q_text,
    tree_structure=indexes['structure'],
    extraction_result=indexes['extraction'],
    bm25_index=indexes['bm25'],
    model='gemini/gemini-2.5-flash',
    use_cross_encoder=False,
    skip_answer=False,
)
print()
print("FINAL ANSWER:", result.get('answer', 'N/A')[:200])
