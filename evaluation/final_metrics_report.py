"""
Final comprehensive FinanceBench metrics report.
Uses financebench_results.json (most recent complete run, May 13 2026)
and financebench_by_doc/ (retrieval-focused run, May 12 2026).
"""
import json, os, re
from collections import defaultdict, Counter

print("=" * 70)
print("  FINANCEBENCH EVALUATION - COMPLETE METRICS REPORT")
print("  All 150 questions | 84 documents | FinanceBench Open Source")
print("=" * 70)

# === SOURCE 1: financebench_results.json (latest complete run with answers) ===
main_data = json.load(open('financebench_results.json'))
main_results = main_data['results']
print(f"\n[Source: financebench_results.json]")
print(f"  Model: {main_data['metadata']['model']}")
print(f"  Timestamp: {main_data['metadata']['timestamp']}")
print(f"  Total questions: {len(main_results)}")
print(f"  All answered: {sum(1 for r in main_results if r.get('generated_answer') and r['generated_answer'] != '[skipped]')}/150")

# Confidence
confs = Counter(r.get('confidence', 'N/A') for r in main_results)
print(f"  Confidence: high={confs.get('high',0)}, medium={confs.get('medium',0)}, low={confs.get('low',0)}")

# Retrieval metrics (use .get() since some results may be missing fields)
r5 = [r.get('recall@5', 0) for r in main_results]
m5 = [r.get('mrr@5', 0) for r in main_results]
h5 = [r.get('hit@5', 0) for r in main_results]
pa = [r.get('page_accuracy', 0) for r in main_results]
lat = [r.get('latency_sec', 0) for r in main_results]

# Count how many have full metrics
full_metrics = sum(1 for r in main_results if 'mrr@5' in r and 'page_accuracy' in r)
print(f"  With full retrieval metrics: {full_metrics}/150")

print(f"\n{'─'*70}")
print(f"  RETRIEVAL METRICS (financebench_results.json)")
print(f"{'─'*70}")
print(f"  Recall@5:        {sum(r5)/len(r5):.4f}")
print(f"  MRR@5:           {sum(m5)/len(m5):.4f}")
print(f"  Hit@5:           {sum(h5)/len(h5):.4f}  ({sum(1 for x in h5 if x > 0)}/150 questions)")
print(f"  Page Accuracy:   {sum(pa)/len(pa):.4f}")
print(f"  Avg Latency:     {sum(lat)/len(lat):.2f}s")

# === SOURCE 2: per-doc results (better retrieval metrics) ===
all_q_perdoc = []
for f in sorted(os.listdir('financebench_by_doc')):
    if f.endswith('.json'):
        data = json.load(open(os.path.join('financebench_by_doc', f)))
        for q in data.get('questions', []):
            all_q_perdoc.append(q)

r5_pd = [q['recall@5'] for q in all_q_perdoc]
m5_pd = [q['mrr@5'] for q in all_q_perdoc]
h5_pd = [q['hit@5'] for q in all_q_perdoc]
pa_pd = [q['page_accuracy'] for q in all_q_perdoc]
lat_pd = [q['latency_sec'] for q in all_q_perdoc]

print(f"\n{'─'*70}")
print(f"  RETRIEVAL METRICS (financebench_by_doc/ - retrieval-focused run)")
print(f"{'─'*70}")
print(f"  Recall@5:        {sum(r5_pd)/len(r5_pd):.4f}")
print(f"  MRR@5:           {sum(m5_pd)/len(m5_pd):.4f}")
print(f"  Hit@5:           {sum(h5_pd)/len(h5_pd):.4f}  ({sum(1 for x in h5_pd if x > 0)}/150 questions)")
print(f"  Page Accuracy:   {sum(pa_pd)/len(pa_pd):.4f}")
print(f"  Avg Latency:     {sum(lat_pd)/len(lat_pd):.2f}s")

# === ANSWER ACCURACY (from financebench_results.json - the one with actual answers) ===
def compute_answer_accuracy(results):
    """Check if key numbers from ground truth appear in generated answer."""
    correct = 0
    details = []
    for r in results:
        gt = str(r.get('ground_truth_answer', '')).strip()
        gen = str(r.get('generated_answer', '')).strip()
        
        # Clean both
        gen_clean = gen.replace(',', '').replace('$', '').lower()
        gt_clean = gt.replace(',', '').replace('$', '').lower()
        
        # Multiple matching strategies
        matched = False
        
        # Strategy 1: Extract numbers >= 3 digits from GT and check if in generated
        gt_numbers = re.findall(r'\d+\.?\d*', gt_clean)
        for num in gt_numbers:
            if len(num) >= 3 and num in gen_clean:
                matched = True
                break
        
        # Strategy 2: For short answers, check keyword overlap
        if not matched and len(gt.split()) <= 10:
            gt_words = set(gt_clean.split())
            gen_words = set(gen_clean.split())
            # Remove common words
            stop = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'of', 'in', 'to', 'for', 'and', 'or', 'no', 'yes'}
            gt_key = gt_words - stop
            if gt_key and len(gt_key.intersection(gen_words)) / len(gt_key) >= 0.5:
                matched = True
        
        # Strategy 3: For percentage answers
        gt_pcts = re.findall(r'(\d+\.?\d*)%', gt_clean)
        for pct in gt_pcts:
            if pct in gen_clean:
                matched = True
                break
        
        if matched:
            correct += 1
        details.append({'matched': matched, 'gt': gt[:50], 'gen': gen[:50]})
    
    return correct, details

correct, details = compute_answer_accuracy(main_results)
print(f"\n{'─'*70}")
print(f"  ANSWER ACCURACY (string-match heuristic)")
print(f"{'─'*70}")
print(f"  Correct (contains key answer): {correct}/150 = {correct/150*100:.1f}%")

# Refusals
refusals = sum(1 for r in main_results 
               if any(p in str(r.get('generated_answer','')).lower() 
                      for p in ['cannot find', 'unable to', 'i cannot', 'not available', 'no relevant']))
print(f"  Refusals/Unable to answer:     {refusals}/150")
print(f"  Attempted with answer:         {150-refusals}/150")
if (150-refusals) > 0:
    print(f"  Accuracy (excl. refusals):     {correct}/{150-refusals} = {correct/(150-refusals)*100:.1f}%")

# === BREAKDOWN BY QUESTION TYPE ===
print(f"\n{'─'*70}")
print(f"  BREAKDOWN BY QUESTION TYPE (financebench_results.json)")
print(f"{'─'*70}")

by_type = defaultdict(list)
for r in main_results:
    by_type[r.get('question_type', 'unknown')].append(r)

for qtype in sorted(by_type.keys()):
    qs = by_type[qtype]
    r5_t = [q.get('recall@5', 0) for q in qs]
    m5_t = [q.get('mrr@5', 0) for q in qs]
    h5_t = [q.get('hit@5', 0) for q in qs]
    pa_t = [q.get('page_accuracy', 0) for q in qs]
    correct_t, _ = compute_answer_accuracy(qs)
    
    print(f"\n  {qtype} (n={len(qs)}):")
    print(f"    Recall@5:      {sum(r5_t)/len(r5_t):.4f}")
    print(f"    MRR@5:         {sum(m5_t)/len(m5_t):.4f}")
    print(f"    Hit@5:         {sum(h5_t)/len(h5_t):.4f}")
    print(f"    Page Accuracy: {sum(pa_t)/len(pa_t):.4f}")
    print(f"    Answer Acc:    {correct_t}/{len(qs)} = {correct_t/len(qs)*100:.1f}%")

# === BREAKDOWN BY REASONING TYPE ===
print(f"\n{'─'*70}")
print(f"  BREAKDOWN BY QUESTION REASONING (financebench_results.json)")
print(f"{'─'*70}")

by_reasoning = defaultdict(list)
for r in main_results:
    reasoning = r.get('question_reasoning') or 'None'
    by_reasoning[reasoning].append(r)

for qr in sorted(by_reasoning.keys(), key=str):
    qs = by_reasoning[qr]
    if len(qs) < 3:  # skip tiny categories
        continue
    r5_t = [q.get('recall@5', 0) for q in qs]
    h5_t = [q.get('hit@5', 0) for q in qs]
    pa_t = [q.get('page_accuracy', 0) for q in qs]
    correct_t, _ = compute_answer_accuracy(qs)
    
    print(f"\n  {qr} (n={len(qs)}):")
    print(f"    Recall@5:      {sum(r5_t)/len(r5_t):.4f}")
    print(f"    Hit@5:         {sum(h5_t)/len(h5_t):.4f}")
    print(f"    Page Accuracy: {sum(pa_t)/len(pa_t):.4f}")
    print(f"    Answer Acc:    {correct_t}/{len(qs)} = {correct_t/len(qs)*100:.1f}%")

# === PER-DOC RETRIEVAL BREAKDOWN (from per-doc files) ===
print(f"\n{'─'*70}")
print(f"  BEST RETRIEVAL METRICS BY QUESTION TYPE (financebench_by_doc/)")
print(f"{'─'*70}")

by_type_pd = defaultdict(list)
for q in all_q_perdoc:
    by_type_pd[q.get('question_type', 'unknown')].append(q)

for qtype in sorted(by_type_pd.keys()):
    qs = by_type_pd[qtype]
    r5_t = [q['recall@5'] for q in qs]
    h5_t = [q['hit@5'] for q in qs]
    pa_t = [q['page_accuracy'] for q in qs]
    print(f"\n  {qtype} (n={len(qs)}):")
    print(f"    Recall@5:      {sum(r5_t)/len(r5_t):.4f}")
    print(f"    Hit@5:         {sum(h5_t)/len(h5_t):.4f}")
    print(f"    Page Accuracy: {sum(pa_t)/len(pa_t):.4f}")

print(f"\n{'='*70}")
print(f"  SUMMARY")
print(f"{'='*70}")
print(f"  Total FinanceBench questions:  150")
print(f"  Documents indexed:             84")
print(f"  Questions answered:            {150 - refusals}/150")
print(f"  Answer accuracy (heuristic):   {correct/150*100:.1f}%")
print(f"  Best retrieval Hit@5:          {sum(h5_pd)/len(h5_pd):.4f} (per-doc run)")
print(f"  Best retrieval Recall@5:       {sum(r5_pd)/len(r5_pd):.4f} (per-doc run)")
print(f"  Latest run Hit@5:              {sum(h5)/len(h5):.4f} (main results)")
print(f"  Latest run Recall@5:           {sum(r5)/len(r5):.4f} (main results)")
print(f"{'='*70}")
