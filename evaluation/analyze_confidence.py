"""Analyze confidence drop: compare retrieval details vs confidence."""
import json

r = json.load(open("evaluation/results.json", encoding="utf-8"))

print("=== SINGLE-DOC QUESTIONS: Confidence vs Retrieval Quality ===")
print(f"{'QID':<10} {'Conf':<8} {'GT Hit':<7} {'Ch':<4} {'Prot':<5} {'Dense Top3':<20} {'Pages':<6}")
print("-" * 70)

conf_with_hit = {"high": 0, "medium": 0, "low": 0}
conf_without_hit = {"high": 0, "medium": 0, "low": 0}
conf_with_dense_hit = {"high": 0, "medium": 0, "low": 0}

for run in r["runs"]:
    day = run["day"]
    for q in run["single_doc_results"]:
        rd = q.get("retrieval_details", {})
        gt = set(q.get("ground_truth_pages", []))
        top5 = set(rd.get("reranked_top5", []))
        prot = rd.get("protected_pages", [])
        dense = rd.get("dense_pages", [])
        conf = q.get("confidence", "unknown")
        hit = bool(gt & top5)
        n_pages = q.get("num_source_pages", 0)
        channels = q.get("channels_used", 0)
        dense_hit = bool(gt & set(dense[:5])) if dense else False

        if hit:
            conf_with_hit[conf] = conf_with_hit.get(conf, 0) + 1
        else:
            conf_without_hit[conf] = conf_without_hit.get(conf, 0) + 1

        if dense_hit:
            conf_with_dense_hit[conf] = conf_with_dense_hit.get(conf, 0) + 1

        dense_str = str(dense[:3]) if dense else "N/A"
        print(f"D{day:02d}_{q['id']:<6} {conf:<8} {str(hit):<7} {channels:<4} {len(prot):<5} {dense_str:<20} {n_pages}")

print()
print("=== CONFIDENCE BY GT HIT STATUS ===")
print(f"When GT page IS in top-5:     {conf_with_hit}")
print(f"When GT page NOT in top-5:    {conf_without_hit}")
print(f"When dense found GT page:     {conf_with_dense_hit}")

print()
print("=== CROSS-DOC CONFIDENCE ===")
cross_conf = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
for run in r["runs"]:
    for q in run.get("cross_doc_results", []):
        c = q.get("confidence", "unknown")
        cross_conf[c] = cross_conf.get(c, 0) + 1
print(f"Cross-doc confidence: {cross_conf}")

print()
print("=== DAYS WITH DENSE vs WITHOUT ===")
for run in r["runs"]:
    day = run["day"]
    has_dense = any(
        q.get("retrieval_details", {}).get("dense_pages")
        for q in run["single_doc_results"]
    )
    m = run["metrics"]
    print(f"Day {day:2d} | dense={'YES' if has_dense else 'NO ':3s} | "
          f"high={m['confidence_high']:2d} med={m['confidence_medium']:2d} low={m['confidence_low']:2d} | "
          f"MRR={m.get('mrr_at_5','N/A')} Recall={m.get('recall_at_5','N/A')}")
