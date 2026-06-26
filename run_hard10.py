"""Run 10 hardest FinanceBench questions with full answer generation."""
import json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from evaluation.run_financebench import load_questions, run_question

# Load hard10 IDs
hard_ids = open('evaluation/hard10_ids.txt').read().strip().split('\n')
print(f'Hard IDs: {hard_ids}')

questions = load_questions()
hard_qs = [q for q in questions if q['financebench_id'] in hard_ids]
print(f'Found {len(hard_qs)} hard questions\n')

model = 'cerebras/qwen-3-235b-a22b-instruct-2507'
results = []
output_path = 'evaluation/hard10_with_answers.json'

for i, q in enumerate(hard_qs, 1):
    print(f'[{i}/{len(hard_qs)}] {q["financebench_id"]} - {q["company"]}')
    print(f'  Q: {q["question"][:90]}')
    try:
        entry = run_question(q, model, skip_answer=False)
        if not entry.get('skipped'):
            print(f'  GT: {entry["ground_truth_pages"]}  |  Top5: {entry["retrieved_pages_top5"]}')
            print(f'  Recall@5={entry["recall@5"]:.2f}  MRR@5={entry["mrr@5"]:.2f}  ({entry["latency_sec"]:.1f}s)')
            print(f'  Answer: {entry["generated_answer"][:120]}')
            print(f'  GT Answer: {q["answer"][:120]}')
        else:
            print(f'  SKIPPED: {entry.get("error")}')
    except Exception as e:
        print(f'  ERROR: {e}')
        entry = {
            "financebench_id": q["financebench_id"],
            "company": q["company"],
            "doc_name": q["doc_name"],
            "question": q["question"],
            "error": str(e),
            "skipped": True,
        }
    results.append(entry)
    # Save incrementally
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print()

# Summary
evaluated = [r for r in results if not r.get('skipped')]
n = len(evaluated)
if n:
    print('=' * 60)
    print(f'HARD10 SUMMARY ({n} evaluated):')
    print(f'  Hit@5:    {sum(r["hit@5"] for r in evaluated)/n:.2%}')
    print(f'  Recall@5: {sum(r["recall@5"] for r in evaluated)/n:.4f}')
    print(f'  MRR@5:    {sum(r["mrr@5"] for r in evaluated)/n:.4f}')
    print(f'  Avg latency: {sum(r["latency_sec"] for r in evaluated)/n:.1f}s')

print(f'\nSaved to {output_path}')
