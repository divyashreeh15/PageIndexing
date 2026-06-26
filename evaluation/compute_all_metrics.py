"""Compute full metrics for all 150 FinanceBench questions from per-doc results."""
import json, os
from collections import defaultdict

all_questions = []
for f in sorted(os.listdir('financebench_by_doc')):
    if f.endswith('.json'):
        data = json.load(open(os.path.join('financebench_by_doc', f)))
        for q in data.get('questions', []):
            all_questions.append(q)

print(f"Total questions: {len(all_questions)}")

# Count answered
has_answer = sum(1 for q in all_questions if q.get('generated_answer'))
skipped = sum(1 for q in all_questions if q.get('skipped'))
print(f"With generated answer: {has_answer}")
print(f"Skipped: {skipped}")

# Show a sample
q0 = all_questions[0]
print(f"\nSample question:")
print(f"  Q: {q0['question'][:100]}...")
print(f"  Ground truth: {q0['ground_truth_answer']}")
print(f"  Generated: {str(q0.get('generated_answer',''))[:150]}...")
print(f"  Confidence: {q0.get('confidence')}")
print(f"  Ground truth pages: {q0.get('ground_truth_pages')}")
print(f"  Retrieved top5: {q0.get('retrieved_pages_top5')}")

# Compute overall metrics
recall5_vals = [q['recall@5'] for q in all_questions if q.get('recall@5') is not None]
mrr5_vals = [q['mrr@5'] for q in all_questions if q.get('mrr@5') is not None]
hit5_vals = [q['hit@5'] for q in all_questions if q.get('hit@5') is not None]
page_acc_vals = [q['page_accuracy'] for q in all_questions if q.get('page_accuracy') is not None]
latency_vals = [q['latency_sec'] for q in all_questions if q.get('latency_sec') is not None]

print(f"\n{'='*60}")
print(f"OVERALL METRICS (n={len(recall5_vals)})")
print(f"{'='*60}")
print(f"  Recall@5:       {sum(recall5_vals)/len(recall5_vals):.4f}")
print(f"  MRR@5:          {sum(mrr5_vals)/len(mrr5_vals):.4f}")
print(f"  Hit@5:          {sum(hit5_vals)/len(hit5_vals):.4f}")
print(f"  Page Accuracy:  {sum(page_acc_vals)/len(page_acc_vals):.4f}")
print(f"  Avg Latency:    {sum(latency_vals)/len(latency_vals):.2f}s")

# Breakdown by question_type
by_type = defaultdict(list)
by_reasoning = defaultdict(list)
for q in all_questions:
    by_type[q.get('question_type', 'unknown')].append(q)
    by_reasoning[q.get('question_reasoning', 'unknown')].append(q)

print(f"\n{'='*60}")
print("BY QUESTION TYPE")
print(f"{'='*60}")
for qtype, qs in sorted(by_type.items()):
    r5 = [q['recall@5'] for q in qs if q.get('recall@5') is not None]
    m5 = [q['mrr@5'] for q in qs if q.get('mrr@5') is not None]
    h5 = [q['hit@5'] for q in qs if q.get('hit@5') is not None]
    pa = [q['page_accuracy'] for q in qs if q.get('page_accuracy') is not None]
    lat = [q['latency_sec'] for q in qs if q.get('latency_sec') is not None]
    print(f"\n  {qtype} (n={len(qs)}):")
    if r5:
        print(f"    Recall@5:      {sum(r5)/len(r5):.4f}")
        print(f"    MRR@5:         {sum(m5)/len(m5):.4f}")
        print(f"    Hit@5:         {sum(h5)/len(h5):.4f}")
        print(f"    Page Accuracy: {sum(pa)/len(pa):.4f}")
        print(f"    Avg Latency:   {sum(lat)/len(lat):.2f}s")

print(f"\n{'='*60}")
print("BY QUESTION REASONING")
print(f"{'='*60}")
for qr, qs in sorted(by_reasoning.items(), key=lambda x: str(x[0])):
    r5 = [q['recall@5'] for q in qs if q.get('recall@5') is not None]
    m5 = [q['mrr@5'] for q in qs if q.get('mrr@5') is not None]
    h5 = [q['hit@5'] for q in qs if q.get('hit@5') is not None]
    pa = [q['page_accuracy'] for q in qs if q.get('page_accuracy') is not None]
    lat = [q['latency_sec'] for q in qs if q.get('latency_sec') is not None]
    print(f"\n  {qr} (n={len(qs)}):")
    if r5:
        print(f"    Recall@5:      {sum(r5)/len(r5):.4f}")
        print(f"    MRR@5:         {sum(m5)/len(m5):.4f}")
        print(f"    Hit@5:         {sum(h5)/len(h5):.4f}")
        print(f"    Page Accuracy: {sum(pa)/len(pa):.4f}")
        print(f"    Avg Latency:   {sum(lat)/len(lat):.2f}s")

# Check for answer accuracy (LLM judge)
judge_fields = ['judge_verdict', 'is_correct', 'correct', 'accuracy', 'answer_correct']
found_judge = None
for field in judge_fields:
    count = sum(1 for q in all_questions if q.get(field) is not None)
    if count > 0:
        found_judge = field
        print(f"\n\nFound judge field '{field}' in {count} questions")

if found_judge:
    correct = sum(1 for q in all_questions if q.get(found_judge) in ['correct', True, 1])
    incorrect = sum(1 for q in all_questions if q.get(found_judge) in ['incorrect', False, 0])
    print(f"  Correct: {correct}/{len(all_questions)} = {correct/len(all_questions)*100:.1f}%")
    print(f"  Incorrect: {incorrect}")
else:
    print("\n\nNo LLM judge/accuracy field found in results.")
    print("Available keys in first result:", list(all_questions[0].keys()))

# Check confidence distribution
conf_dist = defaultdict(int)
for q in all_questions:
    conf_dist[q.get('confidence', 'N/A')] += 1
print(f"\nConfidence distribution: {dict(conf_dist)}")
