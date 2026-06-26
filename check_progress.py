import json
with open('evaluation/financebench_results.json') as f:
    data = json.load(f)
results = data.get('results', [])
print(f'Completed: {len(results)}/50')
if results:
    hits = sum(1 for r in results if any(p in r['retrieved_pages_top5'] for p in r['ground_truth_pages']))
    recall = sum(r['recall@5'] for r in results) / len(results)
    mrr = sum(r['mrr@5'] for r in results) / len(results)
    lats = [r['latency_sec'] for r in results]
    print(f'Hit@5:    {hits}/{len(results)} = {hits/len(results)*100:.1f}%')
    print(f'Recall@5: {recall*100:.1f}%')
    print(f'MRR@5:    {mrr*100:.1f}%')
    print(f'Avg lat:  {sum(lats)/len(lats):.1f}s')
    for r in results:
        hit = any(p in r['retrieved_pages_top5'] for p in r['ground_truth_pages'])
        label = "HIT " if hit else "MISS"
        print(f'  [{label}] {r["financebench_id"]}  R={r["recall@5"]:.2f}  MRR={r["mrr@5"]:.2f}')
