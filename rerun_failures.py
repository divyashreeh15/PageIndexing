"""Re-run the 5 failed questions to test if improvements help."""
import json
import sys
sys.path.insert(0, '.')
from evaluation.run_financebench import run_question, load_questions, compute_retrieval_metrics

# Load all questions
all_questions = load_questions()
q_by_id = {q["financebench_id"]: q for q in all_questions}

# Load existing results to find failures
d = json.load(open('evaluation/financebench_results.json'))
results = d['results']
missed = [x for x in results if not x.get('skipped') and not x.get('hit@5')]

print(f"Found {len(missed)} failed questions. Re-running first 5 (skip_answer=True)...\n")
model = "gemini/gemini-2.5-flash"

improved = 0
for i, old in enumerate(missed[:5], 1):
    fid = old['financebench_id']
    q = q_by_id[fid]
    
    print(f"{'='*70}")
    print(f"[{i}/5] {fid} — {old['company']}")
    print(f"  Q: {q['question'][:80]}...")
    print(f"  GT pages: {old['ground_truth_pages']}")
    print(f"  OLD top-5: {old['retrieved_pages_top5']} (hit@5={old['hit@5']})")
    
    new_result = run_question(q, model, skip_answer=True)
    
    new_top5 = new_result['retrieved_pages_top5']
    new_hit = new_result['hit@5']
    
    status = "IMPROVED!" if new_hit and not old['hit@5'] else ("SAME" if new_hit == old['hit@5'] else "REGRESSED")
    if new_hit and not old['hit@5']:
        improved += 1
    
    print(f"  NEW top-5: {new_top5} (hit@5={new_hit}) [{status}]")
    print(f"  NEW recall@5={new_result['recall@5']:.2f} mrr@5={new_result['mrr@5']:.2f}")
    print()

print(f"\n{'='*70}")
print(f"SUMMARY: {improved}/5 failures now fixed by improvements")
