"""Quick script to print the cumulative evaluation summary."""
import json

r = json.load(open("evaluation/results.json", encoding="utf-8"))
print("Days completed:", [run["day"] for run in r["runs"]])
print()

s = r.get("summary", {})
print("=== CUMULATIVE SUMMARY (All 10 Days) ===")
print(f"Total questions run: {s.get('total_questions_run', '?')}")
print(f"Overall avg latency: {s.get('overall_avg_latency', '?')}s")
print(f"Confidence: {s.get('overall_confidence', {})}")
print(f"High confidence rate: {s.get('confidence_rate_high', '?')}%")
print(f"With key figures: {s.get('with_key_figures', '?')}/{s.get('total_questions_run', '?')} ({s.get('figure_rate', '?')}%)")
print(f"Cumulative MRR@5: {s.get('cumulative_mrr_at_5', '?')}")
print(f"Cumulative Recall@5: {s.get('cumulative_recall_at_5', '?')}")
print(f"Retrieval questions evaluated: {s.get('retrieval_questions_evaluated', '?')}")
print(f"Complexity breakdown: {json.dumps(s.get('complexity_summary', {}), indent=2)}")
print()

print("=== PER-DAY SUMMARY ===")
for run in r["runs"]:
    m = run.get("metrics", {})
    day = run["day"]
    avg_lat = m.get("avg_latency_sec", 0)
    high = m.get("confidence_high", 0)
    med = m.get("confidence_medium", 0)
    low = m.get("confidence_low", 0)
    mrr = m.get("mrr_at_5", "N/A")
    recall = m.get("recall_at_5", "N/A")
    print(f"Day {day:2d} | Avg lat: {avg_lat:6.1f}s | High: {high} Med: {med} Low: {low} | MRR@5: {mrr} | Recall@5: {recall}")
