import json

data = json.load(open('evaluation/financebench_results.json'))
lines = [json.loads(l) for l in open('evaluation/financebench_open_source.jsonl')]
done_ids = set(r['financebench_id'] for r in data['results'])
all_ids = set(l['financebench_id'] for l in lines)
missing = all_ids - done_ids

print(f"Results: {len(data['results'])}")
print(f"Source: {len(all_ids)}")
print(f"Missing: {len(missing)}")

if missing:
    print("\nMissing questions:")
    for m in sorted(missing):
        match = [l for l in lines if l['financebench_id'] == m][0]
        print(f"  {m} | {match['doc_name']}")
else:
    print("\nAll 150 questions answered!")
