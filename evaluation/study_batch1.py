"""Deep analysis of batch 1 answers vs ground truth."""
import json

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

results = data['results']

batch1_ids = [
    'financebench_id_03069', 'financebench_id_00995', 'financebench_id_01198',
    'financebench_id_00917', 'financebench_id_01279', 'financebench_id_01028',
    'financebench_id_00723', 'financebench_id_00720', 'financebench_id_01964',
    'financebench_id_01981',
]

for r in results:
    if r['financebench_id'] not in batch1_ids:
        continue

    fid = r['financebench_id']
    answer = r.get('generated_answer', '')
    gt = r.get('ground_truth_answer', '')
    conf = r.get('confidence', '?')
    gt_pages = r.get('ground_truth_pages', [])
    retrieved = r.get('retrieved_pages_top5', [])
    bm25 = r.get('bm25_pages', [])
    table_pages = r.get('table_pages', [])
    struct_pages = r.get('structure_pages', [])
    protected = r.get('protected_pages', [])
    recall = r.get('recall@5', 0)
    hit = r.get('hit@5', 0)
    pa = r.get('page_accuracy', 0)
    q_type = r.get('question_type', '?')
    q_reasoning = r.get('question_reasoning', '?')

    print(f"{'='*80}")
    print(f"ID: {fid}")
    print(f"Type: {q_type} | Reasoning: {q_reasoning}")
    print(f"Confidence: {conf} | Recall@5: {recall} | Hit@5: {hit} | PageAcc: {pa}")
    print(f"GT Pages: {gt_pages} | Retrieved Top5: {retrieved}")
    print(f"BM25: {bm25} | Tables: {table_pages} | Structure: {struct_pages[:5]}")
    print(f"Protected: {protected}")
    print()
    print(f"QUESTION: {r['question']}")
    print()
    print(f"GROUND TRUTH:\n{gt}")
    print()
    print(f"GENERATED ANSWER:\n{answer}")
    print()

    # Quick comparison
    gt_lower = gt.lower()
    ans_lower = answer.lower()

    # Check if key numbers from GT appear in answer
    import re
    gt_numbers = re.findall(r'[\d,]+\.?\d*%?', gt)
    matched_nums = [n for n in gt_numbers if n in ans_lower]
    missing_nums = [n for n in gt_numbers if n not in ans_lower]

    # Check if GT pages were retrieved
    gt_page_set = set(gt_pages)
    retrieved_set = set(retrieved)
    pages_found = gt_page_set & retrieved_set
    pages_missed = gt_page_set - retrieved_set

    # Assess answer quality
    issues = []
    if 'cannot' in ans_lower or 'not possible' in ans_lower or 'unable' in ans_lower:
        issues.append("HEDGING: Answer says cannot/unable to determine")
    if not matched_nums and gt_numbers:
        issues.append(f"NUMBERS MISSING: GT has {gt_numbers} but none found in answer")
    if missing_nums:
        issues.append(f"PARTIAL NUMBERS: Missing {missing_nums} from GT")
    if pages_missed:
        issues.append(f"RETRIEVAL GAP: GT pages {pages_missed} not in top-5")
    if conf == 'low':
        issues.append("LOW CONFIDENCE")

    if issues:
        print("ISSUES:")
        for iss in issues:
            print(f"  - {iss}")
    else:
        print("ASSESSMENT: Looks good - key figures match GT")
    print()
