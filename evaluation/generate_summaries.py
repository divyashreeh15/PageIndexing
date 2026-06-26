"""Generate page summaries for hard10 test documents."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pageindexing.page_summaries import generate_page_summaries, save_summaries

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Get unique doc names from hard10
fb = [json.loads(line) for line in open('evaluation/financebench_open_source.jsonl')]
hard_ids = open('evaluation/hard10_ids.txt').read().strip().split('\n')
hard_qs = [q for q in fb if q['financebench_id'] in hard_ids]

doc_names = list(set(q['doc_name'] for q in hard_qs))
print(f"Generating summaries for {len(doc_names)} documents: {doc_names}")

for doc_name in doc_names:
    summary_path = os.path.join(RESULTS_DIR, f"{doc_name}_summaries.json")
    
    # Skip if already generated
    if os.path.exists(summary_path):
        print(f"\n  {doc_name}: already exists, skipping")
        continue
    
    tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
    if not os.path.exists(tables_path):
        print(f"\n  {doc_name}: no tables JSON, skipping")
        continue
    
    print(f"\n  {doc_name}:")
    extraction = json.load(open(tables_path, encoding='utf-8'))
    
    summaries = generate_page_summaries(extraction, model='gemini/gemini-2.5-flash')
    if summaries:
        save_summaries(summaries, summary_path)
    else:
        print(f"    WARNING: no summaries generated")
