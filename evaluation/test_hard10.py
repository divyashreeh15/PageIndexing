"""Test the 10 hardest questions (previously missed) with the improved pipeline."""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pageindexing.retriever import query_document
from pageindexing.bm25_index import BM25Index
from pageindexing.page_summaries import load_summaries, generate_extractive_summaries, save_summaries

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Load questions
fb = [json.loads(line) for line in open('evaluation/financebench_open_source.jsonl')]
hard_ids = open('evaluation/hard10_ids.txt').read().strip().split('\n')
hard_qs = [q for q in fb if q['financebench_id'] in hard_ids]

results = []
for i, q in enumerate(hard_qs):
    doc_name = q['doc_name']
    question = q['question']
    gt_pages = [e['evidence_page_num'] for e in q['evidence']]
    
    structure_path = os.path.join(RESULTS_DIR, f"{doc_name}_structure.json")
    tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
    bm25_path = os.path.join(RESULTS_DIR, f"{doc_name}_bm25.json")
    
    if not os.path.exists(structure_path):
        print(f'[{i+1}/10] SKIP {doc_name} - not indexed')
        continue
    
    tree_data = json.load(open(structure_path, encoding='utf-8'))
    tree = tree_data.get("structure", tree_data)
    if not isinstance(tree, list):
        tree = [tree]
    extraction = json.load(open(tables_path, encoding='utf-8'))
    bm25 = BM25Index.load(bm25_path)
    
    # Load or generate extractive summaries
    summary_path = os.path.join(RESULTS_DIR, f"{doc_name}_summaries.json")
    summaries = load_summaries(summary_path)
    if not summaries:
        summaries = generate_extractive_summaries(extraction)
        if summaries:
            save_summaries(summaries, summary_path)
    
    print(f'\n[{i+1}/10] {doc_name} | GT={gt_pages}')
    print(f'  Q: {question[:90]}...')
    
    t0 = time.time()
    result = query_document(
        question=question,
        tree_structure=tree,
        extraction_result=extraction,
        bm25_index=bm25,
        model='gemini/gemini-2.5-flash',
        skip_answer=True,
        page_summaries=summaries,
    )
    elapsed = time.time() - t0
    
    top5 = result['retrieval_details']['page_rankings'][:5]
    gt_set = set(gt_pages)
    hit = 1 if gt_set & set(top5) else 0
    
    mrr = 0
    for rank, p in enumerate(top5, 1):
        if p in gt_set:
            mrr = 1.0 / rank
            break
    
    status = "HIT" if hit else "MISS"
    print(f'  Top-5: {top5}')
    print(f'  {status}  MRR={mrr:.2f}  ({elapsed:.1f}s)')
    results.append({'hit': hit, 'mrr': mrr})

print(f'\n{"="*60}')
print(f'HARD 10 RESULTS (new pipeline: no CE + section priors + MMR)')
print(f'{"="*60}')
n = len(results)
hits = sum(r['hit'] for r in results)
mrr_avg = sum(r['mrr'] for r in results) / n
print(f'Hit@5: {hits}/{n} = {hits/n*100:.0f}%')
print(f'MRR@5: {mrr_avg:.3f}')
print(f'Previous run: 0/{n} hits, 0.000 MRR (all missed)')
