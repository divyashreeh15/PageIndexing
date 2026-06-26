"""
FinanceBench Ablation Study — Compute retrieval metrics for each channel configuration
using the EXISTING per-question channel data (no re-running needed).

Configurations:
1. BM25-only: only bm25_pages
2. BM25 + Table: bm25_pages ∪ table_pages
3. BM25 + Table + Tree: all channels (no cross-encoder)
4. Full pipeline: all channels + cross-encoder (= retrieved_pages_top5)

For configs 1-3 we simulate by checking if ground_truth_pages intersect
the channel's output pages (top-5 from each).
"""

import json
import os

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
FB_RESULTS = os.path.join(EVAL_DIR, "financebench_results.json")
LLM_JUDGE = os.path.join(EVAL_DIR, "llm_judge_accuracy.json")


def compute_metrics(retrieved_top5, gt_pages):
    """Compute Hit@5, Recall@5, MRR@5, PageAcc from a 5-page list."""
    gt_set = set(gt_pages)
    top5 = retrieved_top5[:5]

    page_acc = 1.0 if top5 and top5[0] in gt_set else 0.0
    hit = 1.0 if gt_set & set(top5) else 0.0
    recall = len(gt_set & set(top5)) / len(gt_set) if gt_set else 0.0
    mrr = 0.0
    for i, p in enumerate(top5):
        if p in gt_set:
            mrr = 1.0 / (i + 1)
            break

    return {"page_acc": page_acc, "hit@5": hit, "recall@5": recall, "mrr@5": mrr}


def rank_pages_by_bm25(bm25_pages):
    """BM25 pages are already ordered by score."""
    return bm25_pages[:5]


def fuse_bm25_table(bm25_pages, table_pages):
    """BM25 + Table: interleave with table priority for overlap pages."""
    # Pages appearing in BOTH channels get priority (agreement signal)
    bm25_set = set(bm25_pages[:10])
    table_set = set(table_pages[:5])
    overlap = bm25_set & table_set

    seen = set()
    result = []
    # Overlap pages first (both channels agree)
    for p in bm25_pages:
        if p in overlap and p not in seen:
            result.append(p)
            seen.add(p)
    # Then BM25 order
    for p in bm25_pages:
        if p not in seen:
            result.append(p)
            seen.add(p)
    # Then table-only pages
    for p in table_pages:
        if p not in seen:
            result.append(p)
            seen.add(p)
    return result[:5]


def fuse_all_channels(bm25_pages, table_pages, structure_pages):
    """BM25 + Table + Structure, no reranking. Simple priority merge."""
    seen = set()
    result = []
    # BM25 first (highest precision)
    for p in bm25_pages[:3]:
        if p not in seen:
            result.append(p)
            seen.add(p)
    # Table pages (strong for numeric queries)
    for p in table_pages[:2]:
        if p not in seen:
            result.append(p)
            seen.add(p)
    # Structure pages
    for p in structure_pages[:3]:
        if p not in seen:
            result.append(p)
            seen.add(p)
    # Fill remaining from BM25
    for p in bm25_pages[3:]:
        if p not in seen:
            result.append(p)
            seen.add(p)
    return result[:5]


def main():
    with open(FB_RESULTS, "r") as f:
        data = json.load(f)

    results = data["results"]
    valid = [r for r in results if not r.get("skipped") and r.get("ground_truth_pages")]

    print(f"Analyzing {len(valid)} questions with ground truth pages\n")

    # Load LLM judge verdicts for answer accuracy by config
    judge_verdicts = {}
    if os.path.isfile(LLM_JUDGE):
        with open(LLM_JUDGE, "r") as f:
            judge_data = json.load(f)
        if isinstance(judge_data, list):
            entries = judge_data
        else:
            entries = judge_data.get("results", [])
        for entry in entries:
            judge_verdicts[entry["financebench_id"]] = entry.get("verdict", "incorrect")

    configs = {
        "BM25-only": [],
        "BM25 + Table": [],
        "BM25 + Table + Tree (no CE)": [],
        "Full (+ Cross-Encoder)": [],
    }

    for r in valid:
        gt = r["ground_truth_pages"]
        bm25 = r.get("bm25_pages", [])
        table = r.get("table_pages", [])
        structure = r.get("structure_pages", [])
        full_top5 = r.get("retrieved_pages_top5", [])

        # Config 1: BM25 only
        c1 = rank_pages_by_bm25(bm25)
        configs["BM25-only"].append(compute_metrics(c1, gt))

        # Config 2: BM25 + Table
        c2 = fuse_bm25_table(bm25, table)
        configs["BM25 + Table"].append(compute_metrics(c2, gt))

        # Config 3: All channels, no cross-encoder reranking
        c3 = fuse_all_channels(bm25, table, structure)
        configs["BM25 + Table + Tree (no CE)"].append(compute_metrics(c3, gt))

        # Config 4: Full pipeline (actual result from run)
        configs["Full (+ Cross-Encoder)"].append(compute_metrics(full_top5, gt))

    # Print results table
    print(f"{'Configuration':<30} {'Hit@5':>7} {'Recall@5':>9} {'MRR@5':>7} {'PageAcc':>8}")
    print("-" * 65)
    for name, metrics_list in configs.items():
        n = len(metrics_list)
        hit = sum(m["hit@5"] for m in metrics_list) / n
        recall = sum(m["recall@5"] for m in metrics_list) / n
        mrr = sum(m["mrr@5"] for m in metrics_list) / n
        page_acc = sum(m["page_acc"] for m in metrics_list) / n
        print(f"{name:<30} {hit:>6.1%} {recall:>8.1%} {mrr:>7.3f} {page_acc:>7.1%}")

    # Answer accuracy (only for full pipeline, from LLM judge)
    if judge_verdicts:
        correct = sum(1 for r in valid if judge_verdicts.get(r["financebench_id"]) == "correct")
        print(f"\n{'Full pipeline answer accuracy (LLM judge):':<45} {correct}/{len(valid)} = {correct/len(valid):.1%}")

    # By question type breakdown for full pipeline
    print("\n\n=== BY QUESTION TYPE (Full Pipeline) ===")
    print(f"{'Type':<20} {'N':>4} {'Hit@5':>7} {'Recall@5':>9} {'MRR@5':>7}")
    print("-" * 50)
    type_groups = {}
    for r in valid:
        qt = r.get("question_type", "unknown")
        if qt not in type_groups:
            type_groups[qt] = []
        gt = r["ground_truth_pages"]
        top5 = r.get("retrieved_pages_top5", [])
        type_groups[qt].append(compute_metrics(top5, gt))

    for qt, metrics_list in sorted(type_groups.items()):
        n = len(metrics_list)
        hit = sum(m["hit@5"] for m in metrics_list) / n
        recall = sum(m["recall@5"] for m in metrics_list) / n
        mrr = sum(m["mrr@5"] for m in metrics_list) / n
        print(f"{qt:<20} {n:>4} {hit:>6.1%} {recall:>8.1%} {mrr:>7.3f}")

    # Save ablation results
    output = {
        "n_questions": len(valid),
        "ablation": {},
    }
    for name, metrics_list in configs.items():
        n = len(metrics_list)
        output["ablation"][name] = {
            "hit@5": round(sum(m["hit@5"] for m in metrics_list) / n, 4),
            "recall@5": round(sum(m["recall@5"] for m in metrics_list) / n, 4),
            "mrr@5": round(sum(m["mrr@5"] for m in metrics_list) / n, 4),
            "page_accuracy": round(sum(m["page_acc"] for m in metrics_list) / n, 4),
        }

    out_path = os.path.join(EVAL_DIR, "ablation_financebench.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
