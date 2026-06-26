"""Re-run stale answers that need latest retrieval fixes."""
import json, sys, time
sys.path.insert(0, '.')
from evaluation.run_financebench import load_indexes
from pageindexing.retriever import query_document

MODEL = "gemini/gemini-2.5-flash"
RESULTS_FILE = "evaluation/financebench_results.json"

with open(RESULTS_FILE) as f:
    data = json.load(f)
results = data['results']

stale_ids = ['financebench_id_03069', 'financebench_id_01964']

for r in results:
    if r['financebench_id'] in stale_ids:
        fid = r['financebench_id']
        doc = r['doc_name']
        print(f'Re-running: {fid} | {doc}')
        indexes = load_indexes(doc)
        t0 = time.time()
        result = query_document(
            question=r['question'],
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
        gt = r.get('ground_truth_answer', '')
        print(f'  GT: {gt[:80]}')
        print(f'  ANS ({elapsed:.1f}s): {answer[:150]}')
        print()

with open(RESULTS_FILE, 'w') as f:
    json.dump(data, f, indent=2)
print('Saved.')
