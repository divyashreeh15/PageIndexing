"""Check financebench_results.json consistency and answer quality."""
import json
from collections import Counter

data = json.load(open('financebench_results.json'))
results = data['results']
summary = data['summary']
print(f"financebench_results.json has {len(results)} results")
print(f"Summary total_questions: {summary['total_questions']}")
print(f"Summary evaluated: {summary['evaluated']}")

# Compute overall from this file
r5 = [r['recall@5'] for r in results if r.get('recall@5') is not None]
m5 = [r['mrr@5'] for r in results if r.get('mrr@5') is not None]
h5 = [r['hit@5'] for r in results if r.get('hit@5') is not None]
pa = [r['page_accuracy'] for r in results if r.get('page_accuracy') is not None]
lat = [r['latency_sec'] for r in results if r.get('latency_sec') is not None]
print(f"\nFrom financebench_results.json (n={len(r5)}):")
print(f"  Recall@5:      {sum(r5)/len(r5):.4f}")
print(f"  MRR@5:         {sum(m5)/len(m5):.4f}")
print(f"  Hit@5:         {sum(h5)/len(h5):.4f}")
print(f"  Page Accuracy: {sum(pa)/len(pa):.4f}")
print(f"  Avg Latency:   {sum(lat)/len(lat):.2f}s")

# Confidence distribution
confs = Counter(r.get('confidence', 'N/A') for r in results)
print(f"\nConfidence distribution: {dict(confs)}")

# Check how many gave real answers vs refusals
refusals = 0
for r in results:
    ans = str(r.get('generated_answer', '')).lower()
    if 'cannot find' in ans or 'not found' in ans or 'unable to' in ans or 'i cannot' in ans or 'no relevant' in ans:
        refusals += 1
print(f"\nRefusals/unable to answer: {refusals}/{len(results)}")

# Now do answer accuracy check - simple string matching for numeric answers
correct_count = 0
partially_correct = 0
wrong = 0
comparison = []

for r in results:
    gt = str(r.get('ground_truth_answer', '')).strip()
    gen = str(r.get('generated_answer', '')).strip()
    
    # Extract key numbers from ground truth
    import re
    gt_numbers = re.findall(r'[\d,]+\.?\d*', gt.replace(',', ''))
    
    # Check if ground truth numbers appear in generated answer
    gen_clean = gen.replace(',', '').replace('$', '')
    
    found = False
    for num in gt_numbers:
        if num in gen_clean:
            found = True
            break
    
    if found:
        correct_count += 1
    else:
        # Check if it's a refusal
        ans_lower = gen.lower()
        if any(phrase in ans_lower for phrase in ['cannot find', 'not found', 'unable to', 'i cannot', 'no relevant', 'not available']):
            wrong += 1
        else:
            partially_correct += 1
    
    comparison.append({
        'id': r['financebench_id'],
        'gt': gt[:60],
        'gen_start': gen[:80],
        'match': found
    })

total = len(results)
print(f"\n{'='*60}")
print(f"ANSWER ACCURACY (simple string matching)")
print(f"{'='*60}")
print(f"  Exact/Contains match: {correct_count}/{total} = {correct_count/total*100:.1f}%")
print(f"  Refusals:             {wrong}/{total}")
print(f"  Partial/Other:        {partially_correct}/{total}")

# Show some wrong answers
print(f"\n{'='*60}")
print(f"SAMPLE WRONG/REFUSED ANSWERS (first 10)")
print(f"{'='*60}")
wrong_list = [c for c in comparison if not c['match']]
for c in wrong_list[:10]:
    print(f"  ID: {c['id']}")
    print(f"    GT:  {c['gt']}")
    print(f"    Gen: {c['gen_start']}")
    print()
