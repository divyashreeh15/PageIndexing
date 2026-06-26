"""Run remaining 100 FinanceBench questions (51-150) and append to results."""
import json
import sys
import time
import os
sys.path.insert(0, '.')

from evaluation.run_financebench import load_indexes
from pageindexing.retriever import query_document

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--batch", type=int, default=0, help="Batch number (0-based, size 10)")
parser.add_argument("--batch-size", type=int, default=10)
args = parser.parse_args()

MODEL = "gemini/gemini-2.5-flash"
RESULTS_FILE = "evaluation/financebench_results.json"

# Load source dataset
lines = [json.loads(l) for l in open('evaluation/financebench_open_source.jsonl')]

# Load existing results
with open(RESULTS_FILE) as f:
    data = json.load(f)
done_ids = set(r['financebench_id'] for r in data['results'])

# Get remaining questions
remaining = [l for l in lines if l['financebench_id'] not in done_ids]
print(f"Total remaining: {len(remaining)}")

# Batch
batch_start = args.batch * args.batch_size
batch_end = batch_start + args.batch_size
batch = remaining[batch_start:batch_end]
print(f"Batch {args.batch}: questions {batch_start+1}-{min(batch_end, len(remaining))} ({len(batch)} items)\n")

if not batch:
    print("No questions in this batch. Done!")
    sys.exit(0)

for n, item in enumerate(batch, 1):
    fid = item['financebench_id']
    doc = item['doc_name']
    question = item['question']
    gt_answer = item.get('answer', '')
    evidence = item.get('evidence', [])
    gt_pages = [e['evidence_page_num'] for e in evidence] if evidence else []
    
    print(f"[{n}/{len(batch)}] {fid} | {doc[:30]}", flush=True)
    
    indexes = load_indexes(doc)
    if indexes is None:
        print(f"  SKIP: index not found for {doc}")
        # Still record it
        data['results'].append({
            'financebench_id': fid,
            'company': item.get('company', ''),
            'doc_name': doc,
            'question': question,
            'question_type': item.get('question_type', ''),
            'question_reasoning': item.get('question_reasoning', ''),
            'ground_truth_answer': gt_answer,
            'ground_truth_pages': gt_pages,
            'generated_answer': '[skipped]',
            'confidence': 'none',
            'skipped': True,
        })
        continue

    t0 = time.time()
    try:
        result = query_document(
            question=question,
            tree_structure=indexes['structure'],
            extraction_result=indexes['extraction'],
            bm25_index=indexes['bm25'],
            model=MODEL,
            use_cross_encoder=False,
            skip_answer=False,
        )
    except Exception as e:
        print(f"  ERROR: {e}")
        result = {'answer': f'Error: {str(e)[:100]}', 'confidence': 'error'}
    elapsed = time.time() - t0

    answer = result.get('answer', '')
    confidence = result.get('confidence', 'unknown')
    top5 = result.get('top_pages', [])[:5]
    
    # Compute metrics
    gt_set = set(gt_pages)
    top5_set = set(top5)
    hit = 1 if gt_set & top5_set else 0
    recall = len(gt_set & top5_set) / max(len(gt_set), 1)
    
    record = {
        'financebench_id': fid,
        'company': item.get('company', ''),
        'doc_name': doc,
        'question': question,
        'question_type': item.get('question_type', ''),
        'question_reasoning': item.get('question_reasoning', ''),
        'ground_truth_answer': gt_answer,
        'ground_truth_pages': gt_pages,
        'retrieved_pages_top5': top5,
        'all_retrieved_pages': result.get('top_pages', []),
        'generated_answer': answer,
        'confidence': confidence,
        'bm25_pages': result.get('bm25_pages', []),
        'table_pages': result.get('table_pages', []),
        'structure_pages': result.get('structure_pages', []),
        'protected_pages': result.get('protected_pages', []),
        'hit@5': hit,
        'recall@5': recall,
        'latency_sec': round(elapsed, 1),
        'skipped': False,
    }
    data['results'].append(record)
    
    print(f"  Answer ({elapsed:.1f}s, {confidence}): {answer[:100]}")
    
    # Save after each question
    with open(RESULTS_FILE, 'w') as f:
        json.dump(data, f, indent=2)

print(f"\nBatch {args.batch} done. Total results now: {len(data['results'])}")
remaining_count = len(remaining) - batch_end
if remaining_count > 0:
    print(f"Run next: python evaluation/run_remaining.py --batch {args.batch + 1}")
else:
    print("ALL DONE! All 150 questions answered.")
