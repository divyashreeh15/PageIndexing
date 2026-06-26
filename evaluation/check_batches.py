import json

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

results = data['results']
bad = {'', '[skipped]', 'Unable to parse answer.', None}
all_bad = [i for i, r in enumerate(results) if r.get('generated_answer', '') in bad]
print(f'Total needing fix: {len(all_bad)}')

for batch in range(3):
    s, e = batch * 10, (batch + 1) * 10
    items = all_bad[s:e]
    if not items:
        break
    print(f'\nBatch {batch} (items {s+1}-{min(e, len(all_bad))}): {len(items)} questions')
    for idx in items:
        r = results[idx]
        print(f'  [{idx}] {r["financebench_id"]} - {r["doc_name"]} - {r["question"][:70]}')
