import json

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

results = data['results']
failed = [r for r in results if r.get('generated_answer') == 'Unable to parse answer.']
worked = [r for r in results if r.get('generated_answer') and r.get('generated_answer') not in ('Unable to parse answer.', '[skipped]')]

print(f'Worked: {len(worked)}, Failed: {len(failed)}')

# Check structure
r = failed[0]
print(f'\nAll keys: {list(r.keys())}')

# Check question types for failures
print('\n=== FAILURE QUESTION TYPES ===')
type_counts = {}
reasoning_counts = {}
for r in failed:
    qt = r.get('question_type', 'unknown')
    qr = r.get('question_reasoning', 'unknown')
    type_counts[qt] = type_counts.get(qt, 0) + 1
    reasoning_counts[qr] = reasoning_counts.get(qr, 0) + 1
print('By type:', type_counts)
print('By reasoning:', reasoning_counts)

# Check if retrieval was successful but answer gen failed
print('\n=== RETRIEVAL FOR FAILURES ===')
for r in failed[:5]:
    print(f"ID: {r['financebench_id']}")
    print(f"  recall@5: {r.get('recall@5')}")
    print(f"  hit@5: {r.get('hit@5')}")
    print(f"  reranked_top5: {r.get('reranked_top5', 'N/A')}")
    print(f"  question_type: {r.get('question_type')}")
    print(f"  question_reasoning: {r.get('question_reasoning')}")
    print()

# Compare failed vs worked question reasoning
print('\n=== WORKED QUESTION REASONING ===')
w_reasoning = {}
for r in worked:
    qr = r.get('question_reasoning', 'unknown')
    w_reasoning[qr] = w_reasoning.get(qr, 0) + 1
print('By reasoning:', w_reasoning)

# Check if failures correlate with specific docs
print('\n=== FAILURES BY DOCUMENT ===')
doc_counts = {}
for r in failed:
    doc = r['doc_name']
    doc_counts[doc] = doc_counts.get(doc, 0) + 1
for doc, count in sorted(doc_counts.items()):
    total_for_doc = sum(1 for r in results if r['doc_name'] == doc)
    print(f"  {doc}: {count}/{total_for_doc} failed")
