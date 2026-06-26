"""Quick analysis of batch 1 results - per-channel hit rates."""
import json

data = json.load(open("evaluation/financebench_results.json"))

bm25_hits = 0
table_hits = 0
struct_hits = 0
top5_hits = 0
total = 0

print("=" * 80)
print("PER-QUESTION CHANNEL ANALYSIS")
print("=" * 80)

for r in data["results"]:
    if r.get("skipped"):
        continue
    total += 1
    gt = set(r["ground_truth_pages"])
    
    bm25 = r.get("bm25_pages", [])[:5]
    table = r.get("table_pages", [])[:5]
    struct = r.get("structure_pages", [])
    top5 = r["retrieved_pages_top5"]
    protected = r.get("protected_pages", [])
    
    bm25_h = bool(gt & set(bm25))
    table_h = bool(gt & set(table))
    struct_h = bool(gt & set(struct))
    top5_h = bool(gt & set(top5))
    
    if bm25_h: bm25_hits += 1
    if table_h: table_hits += 1
    if struct_h: struct_hits += 1
    if top5_h: top5_hits += 1
    
    print(f"\n{r['financebench_id']}")
    print(f"  GT pages: {sorted(gt)}")
    print(f"  BM25 top5:    {bm25} {'HIT' if bm25_h else 'miss'}")
    print(f"  Table top5:   {table} {'HIT' if table_h else 'miss'}")
    print(f"  Structure:    {struct[:10]} ({len(struct)} pages) {'HIT' if struct_h else 'miss'}")
    print(f"  Protected:    {protected}")
    print(f"  Final Top5:   {top5} {'HIT' if top5_h else 'MISS'}  PageAcc={r['page_accuracy']}")

print(f"\n{'=' * 80}")
print(f"CHANNEL HIT RATES (GT page found in channel output)")
print(f"{'=' * 80}")
print(f"  BM25 (top5):    {bm25_hits}/{total} = {bm25_hits/total:.0%}")
print(f"  Table (top5):   {table_hits}/{total} = {table_hits/total:.0%}")
print(f"  Structure (all):{struct_hits}/{total} = {struct_hits/total:.0%}")
print(f"  Final Top5:     {top5_hits}/{total} = {top5_hits/total:.0%}")
