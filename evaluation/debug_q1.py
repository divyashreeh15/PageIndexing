"""Debug Q1: show exact context sent to LLM for 3M 2018 capex question."""
import json, sys, re
sys.path.insert(0, '.')

from evaluation.run_financebench import load_indexes

# Monkey-patch llm_completion to capture the prompt
import pageindexing.llm as llm_mod
original_completion = llm_mod.llm_completion
captured = {}

def capture_completion(model, prompt, max_tokens=None, **kw):
    captured['prompt'] = prompt
    return original_completion(model, prompt, max_tokens=max_tokens, **kw)

llm_mod.llm_completion = capture_completion

# Also patch in retriever
import pageindexing.retriever as ret_mod
ret_mod.llm_completion = capture_completion

from pageindexing.retriever import query_document

doc = '3M_2018_10K'
question = "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response to the question by relying on the details shown in the cash flow statement only."

indexes = load_indexes(doc)
result = query_document(
    question=question,
    tree_structure=indexes['structure'],
    extraction_result=indexes['extraction'],
    bm25_index=indexes['bm25'],
    model='gemini/gemini-2.5-flash',
    use_cross_encoder=False,
    skip_answer=False,
)

prompt = captured.get('prompt', '')
print(f"=== PROMPT LENGTH: {len(prompt)} chars ===\n")

# Find page 60 section in the prompt
idx = prompt.find('--- Page 60')
if idx >= 0:
    print(f"=== PAGE 60 FOUND AT POSITION {idx} ===")
    print(prompt[idx:idx+1500])
else:
    print("!!! PAGE 60 NOT IN PROMPT !!!")
    # Show last 2000 chars of context section
    ctx_start = prompt.find('Document context')
    print(f"Context section starts at: {ctx_start}")
    print(prompt[ctx_start:ctx_start+500])
    print("...")
    print(prompt[-2000:])

print(f"\n=== ANSWER: {result['answer']} ===")
