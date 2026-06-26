"""Check 5 failed questions from FinanceBench results."""
import json

d = json.load(open('evaluation/financebench_results.json'))
r = d['results']
skipped = [x for x in r if x.get('skipped')]
missed = [x for x in r if not x.get('skipped') and not x.get('hit@5')]
hits = [x for x in r if not x.get('skipped') and x.get('hit@5')]

print(f"Total: {len(r)}, Skipped: {len(skipped)}, Hits: {len(hits)}, Misses: {len(missed)}")
print(f"Hit@5: {len(hits)}/{len(hits)+len(missed)} = {len(hits)/(len(hits)+len(missed))*100:.1f}%")
print()
print("="*80)
print("5 FAILED QUESTIONS (ground truth page not in top-5 retrieved)")
print("="*80)

for i, x in enumerate(missed[:5], 1):
    print(f"\n--- Failure #{i} ---")
    print(f"  Company:    {x['company']} ({x['doc_name']})")
    print(f"  Question:   {x['question']}")
    print(f"  Q-Type:     {x.get('question_type', '?')} / {x.get('question_reasoning', '?')}")
    print(f"  GT Pages:   {x['ground_truth_pages']}")
    print(f"  Retrieved:  {x['retrieved_pages_top5']}")
    print(f"  BM25:       {x.get('bm25_pages', [])}")
    print(f"  Tables:     {x.get('table_pages', [])}")
    print(f"  Structure:  {x.get('structure_pages', [])}")
    print(f"  Protected:  {x.get('protected_pages', [])}")
    print(f"  Answer:     {str(x.get('generated_answer', ''))[:120]}")
    print(f"  GT Answer:  {str(x.get('ground_truth_answer', ''))[:120]}")
    print(f"  Latency:    {x.get('latency_sec', 0):.1f}s")
