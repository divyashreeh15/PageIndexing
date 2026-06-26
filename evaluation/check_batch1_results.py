import json

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

results = data['results']
bad = {'', '[skipped]', 'Unable to parse answer.', None}

# Check batch 1 results (indices 30-44 roughly)
batch1_ids = [
    'financebench_id_03069', 'financebench_id_00995', 'financebench_id_01198',
    'financebench_id_00917', 'financebench_id_01279', 'financebench_id_01028',
    'financebench_id_00723', 'financebench_id_00720', 'financebench_id_01964',
    'financebench_id_01981',
]

print("=== BATCH 1 RESULTS ===\n")
for r in results:
    if r['financebench_id'] in batch1_ids:
        answer = r.get('generated_answer', '')
        is_fixed = answer not in bad
        status = "FIXED" if is_fixed else "STILL BROKEN"
        conf = r.get('confidence', '?')
        print(f"[{status}] {r['financebench_id']} ({conf})")
        print(f"  Q: {r['question'][:90]}")
        print(f"  A: {answer[:150]}")
        print(f"  GT: {r.get('ground_truth_answer', '')[:100]}")
        print()

# Overall status
still_bad = sum(1 for r in results if r.get('generated_answer', '') in bad)
total = len(results)
print(f"\n=== OVERALL: {total - still_bad}/{total} answered, {still_bad} still failing ===")
