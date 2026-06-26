"""Analyze where retrieval misses happen - diagnose MRR/Recall failures."""
import json

r = json.load(open("evaluation/results.json", encoding="utf-8"))

miss_count = 0
hit_count = 0
bm25_found = 0
struct_found = 0
table_found = 0
none_found = 0
rerank_demoted = 0

for run in r["runs"]:
    for q in run.get("single_doc_results", []):
        gt = set(q.get("ground_truth_pages", []))
        if not gt:
            continue
        rd = q.get("retrieval_details", {})
        ranked = rd.get("page_rankings", []) or rd.get("fused_pages", [])
        top5 = set(ranked[:5])
        reranked = set(rd.get("reranked_top5", []))
        bm25 = set(rd.get("bm25_pages", []))
        struct = set(rd.get("structure_pages", []))
        tbl = set(rd.get("table_pages", []))
        fused_all = set(rd.get("fused_pages", []))

        if gt & top5:
            hit_count += 1
        else:
            miss_count += 1
            in_bm25 = bool(gt & bm25)
            in_struct = bool(gt & struct)
            in_tbl = bool(gt & tbl)
            in_fused = bool(gt & fused_all)
            # Was it in fused but demoted by reranking?
            demoted = in_fused and not bool(gt & top5)
            if demoted:
                rerank_demoted += 1
            
            qid = q["id"]
            print(f"{qid} GT={sorted(gt)} | top5={sorted(top5)} | bm25={in_bm25} struct={in_struct} tbl={in_tbl} fused_but_demoted={demoted}")
            if not (in_bm25 or in_struct or in_tbl):
                none_found += 1
            if in_bm25:
                bm25_found += 1
            if in_struct:
                struct_found += 1
            if in_tbl:
                table_found += 1

print(f"\n=== RETRIEVAL ANALYSIS ===")
print(f"Hits in top-5: {hit_count}, Misses: {miss_count}")
print(f"Among misses, GT found in:")
print(f"  BM25 channel: {bm25_found}")
print(f"  Structure channel: {struct_found}")
print(f"  Table channel: {table_found}")
print(f"  NO channel at all: {none_found}")
print(f"  In fused set but demoted out of top-5: {rerank_demoted}")
