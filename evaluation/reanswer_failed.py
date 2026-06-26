"""
Re-generate answers for the 32 questions where answer parsing failed.
Patches the existing financebench_results.json in place.
"""
import json
import sys
import time
sys.path.insert(0, '.')

from evaluation.run_financebench import load_indexes
from pageindexing.retriever import query_document

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--batch", type=int, default=0, help="Batch number (0-based, size 10)")
args = parser.parse_args()

MODEL = "gemini/gemini-2.5-flash"
RESULTS_FILE = "evaluation/financebench_results.json"
BAD_ANSWERS = {'', '[skipped]', 'Unable to parse answer.', None}

with open(RESULTS_FILE) as f:
    data = json.load(f)

results = data['results']
all_to_fix = [i for i, r in enumerate(results) if r.get('generated_answer', '') in BAD_ANSWERS]
batch_start = args.batch * 10
batch_end = batch_start + 10
to_fix = all_to_fix[batch_start:batch_end]
print(f"Total needing fix: {len(all_to_fix)} | Batch {args.batch}: questions {batch_start+1}-{min(batch_end, len(all_to_fix))} ({len(to_fix)} items)\n")

for n, idx in enumerate(to_fix, 1):
    r = results[idx]
    fid = r['financebench_id']
    doc = r['doc_name']
    question = r['question']
    print(f"[{n}/{len(to_fix)}] {fid} — {doc[:30]}", flush=True)
    
    indexes = load_indexes(doc)
    if indexes is None:
        print(f"  SKIP: index not found")
        continue

    t0 = time.time()
    result = query_document(
        question=question,
        tree_structure=indexes['structure'],
        extraction_result=indexes['extraction'],
        bm25_index=indexes['bm25'],
        model=MODEL,
        use_cross_encoder=False,
        skip_answer=False,
    )
    elapsed = time.time() - t0

    answer = result.get('answer', '')
    r['generated_answer'] = answer
    r['confidence'] = result.get('confidence', 'unknown')
    print(f"  Answer ({elapsed:.1f}s): {answer[:120]}")

    # Save after each question
    with open(RESULTS_FILE, 'w') as f:
        json.dump(data, f, indent=2)

still_bad = sum(1 for i in all_to_fix if results[i].get('generated_answer', '') in BAD_ANSWERS)
print(f"\nBatch {args.batch} done. Still needing fix: {still_bad}/{len(all_to_fix)}")
if still_bad > 0 and batch_end < len(all_to_fix):
    print(f"Run next batch: python evaluation/reanswer_failed.py --batch {args.batch + 1}")
