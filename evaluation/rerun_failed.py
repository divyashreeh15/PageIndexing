"""Re-run the 51 previously-failed FinanceBench questions with the fixed retriever."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pageindexing.retriever import query_document
from pageindexing.bm25_index import BM25Index
from pageindexing.utils import ConfigLoader

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

config = ConfigLoader().load()
model = getattr(config, 'model', 'gemini/gemini-2.5-flash')

# Load failed IDs
with open(os.path.join(os.path.dirname(__file__), 'failed_ids.json')) as f:
    failed_ids = json.load(f)

# Load questions
with open(os.path.join(os.path.dirname(__file__), 'financebench_open_source.jsonl'), encoding='utf-8') as f:
    all_questions = [json.loads(l) for l in f if l.strip()]

failed_questions = [q for q in all_questions if q['financebench_id'] in failed_ids]
print(f'Re-running {len(failed_questions)} failed questions with fixed retriever')
print(f'Model: {model}')
print()

# Load old results for comparison
with open(os.path.join(os.path.dirname(__file__), 'financebench_results.json'), encoding='utf-8') as f:
    old_data = json.load(f)
old_results = {r['financebench_id']: r for r in old_data['results']}


def load_indexes(doc_name):
    structure_path = os.path.join(RESULTS_DIR, doc_name + '_structure.json')
    tables_path = os.path.join(RESULTS_DIR, doc_name + '_tables.json')
    bm25_path = os.path.join(RESULTS_DIR, doc_name + '_bm25.json')
    for p in [structure_path, tables_path, bm25_path]:
        if not os.path.isfile(p):
            return None
    with open(structure_path, encoding='utf-8') as f:
        structure_data = json.load(f)
    with open(tables_path, encoding='utf-8') as f:
        extraction = json.load(f)
    bm25 = BM25Index.load(bm25_path)
    tree_structure = structure_data.get('structure', structure_data)
    if not isinstance(tree_structure, list):
        tree_structure = [tree_structure]
    return {'structure': tree_structure, 'extraction': extraction, 'bm25': bm25}


def get_gt_pages(q):
    gt = set()
    for ev in q.get('evidence', []):
        pn = ev.get('evidence_page_num')
        if pn is not None:
            gt.add(pn + 1)
    return sorted(gt)


improved = 0
still_missed = 0
new_results = []

for i, q in enumerate(failed_questions, 1):
    doc_name = q['doc_name']
    indexes = load_indexes(doc_name)
    if not indexes:
        print(f'[{i}/{len(failed_questions)}] SKIP {doc_name} (not indexed)')
        continue

    gt_pages = get_gt_pages(q)
    gt_set = set(gt_pages)

    try:
        result = query_document(
            question=q['question'],
            tree_structure=indexes['structure'],
            extraction_result=indexes['extraction'],
            bm25_index=indexes['bm25'],
            model=model,
            use_cross_encoder=False,
            skip_answer=True,
        )
    except Exception as e:
        print(f'[{i}/{len(failed_questions)}] ERROR [{doc_name}]: {e}')
        new_results.append({'id': q['financebench_id'], 'doc': doc_name, 'gt': gt_pages,
                           'old_top5': [], 'new_top5': [], 'old_hit': 0, 'new_hit': 0, 'status': 'ERROR'})
        still_missed += 1
        continue

    rd = result.get('retrieval_details', {})
    top5 = rd.get('reranked_top5', []) or rd.get('page_rankings', [])[:5]
    hit = 1 if gt_set & set(top5) else 0

    old = old_results.get(q['financebench_id'], {})
    old_top5 = old.get('retrieved_pages_top5', [])
    old_hit = 1 if gt_set & set(old_top5) else 0

    status = 'FIXED' if hit and not old_hit else ('STILL MISS' if not hit else 'OK')
    if hit and not old_hit:
        improved += 1
    elif not hit:
        still_missed += 1

    print(f'[{i}/{len(failed_questions)}] {status} [{doc_name[:30]}] GT={gt_pages} New={top5}')
    new_results.append({'id': q['financebench_id'], 'doc': doc_name, 'gt': gt_pages,
                       'old_top5': old_top5, 'new_top5': top5, 'old_hit': old_hit,
                       'new_hit': hit, 'status': status})

print()
print('=' * 60)
print(f'SUMMARY: {len(new_results)} failed questions re-run')
print(f'  FIXED (now hit):    {improved}')
print(f'  STILL MISSED:       {still_missed}')
print(f'  Hit@5: 66.0% -> {(99 + improved) / 150 * 100:.1f}%')

with open(os.path.join(os.path.dirname(__file__), 'rerun_comparison.json'), 'w') as f:
    json.dump({'improved': improved, 'still_missed': still_missed, 'details': new_results}, f, indent=2)
print('Saved to evaluation/rerun_comparison.json')
