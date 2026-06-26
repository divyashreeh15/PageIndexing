"""Quick analysis of failed answer generation in financebench results."""
import json

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

results = data['results']
bad_answers = {'', '[skipped]', 'Unable to parse answer.', None}

failed = [r for r in results if r.get('generated_answer', '') in bad_answers]
low_conf = [r for r in results if r.get('confidence') == 'low' and r not in failed]
no_index = [r for r in results if r.get('error', '').startswith('Document') and 'not indexed' in r.get('error', '')]

print(f"Total questions: {len(results)}")
print(f"Failed (no answer): {len(failed)}")
print(f"Low confidence: {len(low_conf)}")
print(f"Not indexed (missing docs): {len(no_index)}")
print()

# Categorize failures
empty_answer = [r for r in failed if r.get('generated_answer') == '']
none_answer = [r for r in failed if r.get('generated_answer') is None]
parse_fail = [r for r in failed if r.get('generated_answer') == 'Unable to parse answer.']
skipped = [r for r in failed if r.get('generated_answer') == '[skipped]']

print(f"  Empty string answers: {len(empty_answer)}")
print(f"  None answers: {len(none_answer)}")
print(f"  Parse failures: {len(parse_fail)}")
print(f"  Skipped: {len(skipped)}")
print()

# Show first 10 failures
print("=== SAMPLE FAILURES ===")
for r in failed[:10]:
    print(f"ID: {r['financebench_id']}")
    print(f"Doc: {r['doc_name']}")
    print(f"Q: {r['question'][:120]}")
    print(f"Answer: {repr(r.get('generated_answer',''))[:80]}")
    print(f"Error: {r.get('error','(none)')}")
    print(f"Retrieval pages: {r.get('retrieved_pages', [])[:5]}")
    print("---")

# Check not-indexed documents
if no_index:
    print("\n=== MISSING DOCUMENTS (not indexed) ===")
    missing_docs = set(r['doc_name'] for r in no_index)
    for doc in sorted(missing_docs):
        count = sum(1 for r in no_index if r['doc_name'] == doc)
        print(f"  {doc}: {count} questions")

# Show retrieval quality for failures
print("\n=== RETRIEVAL ANALYSIS FOR FAILURES ===")
for r in failed[:5]:
    gt = r.get('ground_truth_pages', [])
    retrieved = r.get('retrieved_pages', [])
    recall = r.get('recall@5', 0)
    print(f"ID: {r['financebench_id']} | GT pages: {gt} | Retrieved: {retrieved[:5]} | Recall@5: {recall}")

# Also check the results.json (custom eval)
print("\n\n=== CUSTOM EVAL (results.json) ===")
with open('evaluation/results.json') as f:
    eval_data = json.load(f)

for run in eval_data.get('runs', []):
    day = run.get('day', '?')
    single_results = run.get('single_doc_results', [])
    cross_results = run.get('cross_doc_results', [])
    
    single_failed = [r for r in single_results if not r.get('answer') or r.get('error')]
    cross_failed = [r for r in cross_results if not r.get('answer') or r.get('error')]
    single_low = [r for r in single_results if r.get('confidence') == 'low']
    cross_low = [r for r in cross_results if r.get('confidence') == 'low']
    
    print(f"Day {day}: Single({len(single_results)}) failed={len(single_failed)} low_conf={len(single_low)} | Cross({len(cross_results)}) failed={len(cross_failed)} low_conf={len(cross_low)}")
    
    for r in single_failed + cross_failed:
        print(f"  FAIL: {r['id']} - {r.get('error', 'empty answer')} - Q: {r['question'][:80]}")
    for r in single_low + cross_low:
        print(f"  LOW:  {r['id']} - Q: {r['question'][:80]}")
        print(f"         Answer: {r.get('answer', '')[:120]}")
