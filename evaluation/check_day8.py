"""Check Day 8 improvement after protected pages fix."""
import json

r = json.load(open("evaluation/results.json", encoding="utf-8"))
for run in r["runs"]:
    if run["day"] == 8:
        m = run["metrics"]
        print(f"Day 8 MRR@5: {m.get('mrr_at_5')}  (was 0.267)")
        print(f"Day 8 Recall@5: {m.get('recall_at_5')}  (was 0.300)")
        print(f"Confidence: high={m['confidence_high']}, med={m['confidence_medium']}")
        for q in run["single_doc_results"]:
            rd = q["retrieval_details"]
            prot = rd.get("protected_pages", [])
            gt = q.get("ground_truth_pages", [])
            top5 = rd.get("reranked_top5", [])
            print(f"  {q['id']}: top5={top5} protected={prot} gt={gt}")
