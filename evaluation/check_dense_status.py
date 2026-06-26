import json
r = json.load(open("evaluation/results.json", encoding="utf-8"))
for run in r["runs"]:
    has_dense = any(
        q.get("retrieval_details", {}).get("dense_pages")
        for q in run["single_doc_results"]
    )
    print(f"Day {run['day']:2d}: dense={'YES' if has_dense else 'NO'}")
