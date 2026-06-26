"""Quick automated accuracy check against ground truth."""
import json, re

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)
results = data['results']

def extract_numbers(text):
    nums = re.findall(r'[-]?\d[\d,]*\.?\d*', text.replace(',', ''))
    return [float(n) for n in nums if len(n) < 15]

def check_answer(gt, ans):
    gt_lower = gt.lower().strip()
    ans_lower = ans.lower().strip()
    
    # Yes/No match
    if gt_lower.startswith('yes') and ('yes' in ans_lower[:100]):
        return 'correct'
    if gt_lower.startswith('no') and ('no ' in ans_lower[:100] or 'not ' in ans_lower[:100] or 'declining' in ans_lower[:200]):
        return 'correct'
    
    # Number-based GT
    gt_nums = extract_numbers(gt)
    if gt_nums:
        main_num = gt_nums[0]
        ans_nums = extract_numbers(ans[:500])
        for n in ans_nums:
            if abs(main_num) < 1:  # percentage/ratio
                if abs(n - main_num) < 0.05:
                    return 'correct'
            elif abs(n - main_num) < 0.01 * max(abs(main_num), 1):
                return 'correct'
            elif abs(main_num) > 100 and abs(n - main_num) / abs(main_num) < 0.02:
                return 'correct'
        for n in ans_nums:
            if abs(main_num) > 0 and abs(n - main_num) / abs(main_num) < 0.15:
                return 'close'
        return 'wrong'
    
    # Text GT - keyword matching
    gt_words = [w for w in re.split(r'[\s,;.()]+', gt_lower) if len(w) > 3]
    matches = sum(1 for w in gt_words if w in ans_lower)
    ratio = matches / max(len(gt_words), 1)
    if ratio >= 0.35:
        return 'correct'
    elif ratio >= 0.15:
        return 'close'
    return 'needs_review'

correct, close, wrong, needs_review = [], [], [], []

for r in results:
    gt = r.get('ground_truth_answer', '')
    ans = r.get('generated_answer', '')
    if not gt:
        needs_review.append(r)
        continue
    verdict = check_answer(gt, ans)
    if verdict == 'correct': correct.append(r)
    elif verdict == 'close': close.append(r)
    elif verdict == 'wrong': wrong.append(r)
    else: needs_review.append(r)

total = len(results)
print('=== ANSWER ACCURACY (automated check) ===')
print(f'  Correct (exact/near match): {len(correct)}/{total}')
print(f'  Close (within 15%):         {len(close)}/{total}')
print(f'  Wrong:                       {len(wrong)}/{total}')
print(f'  Needs manual review:         {len(needs_review)}/{total}')
print(f'  ---')
print(f'  Conservative accuracy: {len(correct)}/{total} = {len(correct)/total*100:.1f}%')
print(f'  Optimistic accuracy:   {len(correct)+len(close)}/{total} = {(len(correct)+len(close))/total*100:.1f}%')

print(f'\n=== WRONG ANSWERS ({len(wrong)}) ===')
for r in wrong:
    gt = r.get('ground_truth_answer', '')
    ans = r.get('generated_answer', '')[:150]
    fid = r['financebench_id']
    doc = r['doc_name']
    print(f'  {fid} | {doc}')
    print(f'    GT:  {gt[:100]}')
    print(f'    ANS: {ans[:100]}')
    print()

print(f'=== CLOSE ANSWERS ({len(close)}) ===')
for r in close:
    gt = r.get('ground_truth_answer', '')
    ans = r.get('generated_answer', '')[:200]
    gt_nums = extract_numbers(gt)
    ans_nums = extract_numbers(ans)
    fid = r['financebench_id']
    doc = r['doc_name']
    gt_n = gt_nums[0] if gt_nums else '?'
    ans_n = ans_nums[0] if ans_nums else '?'
    print(f'  {fid} | {doc} | GT={gt_n} | Ours={ans_n}')

print(f'\n=== NEEDS REVIEW ({len(needs_review)}) ===')
for r in needs_review:
    fid = r['financebench_id']
    doc = r['doc_name']
    conf = r.get('confidence', '?')
    print(f'  {fid} | {doc} | conf={conf}')
