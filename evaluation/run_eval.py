"""
Daily evaluation runner for PageIndexing RAG system.

Runs 10 questions per day (5 single-doc + 5 cross-doc),
records metrics (latency, confidence, channels used, pages retrieved),
and appends results to evaluation/results.json.

Usage:
    python evaluation/run_eval.py --day 1          # Run day 1 questions
    python evaluation/run_eval.py --day 1 --dry-run  # Preview questions only
    python evaluation/run_eval.py --day all         # Run all days
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pageindexing.multi_retriever import DocumentCatalog, DocumentLoader, query_multiple_documents
from pageindexing.retriever import query_document
from pageindexing.utils import ConfigLoader


EVAL_DIR = os.path.join(ROOT, "evaluation")
QUESTIONS_PATH = os.path.join(EVAL_DIR, "questions.json")
RESULTS_PATH = os.path.join(EVAL_DIR, "results.json")


def load_questions():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_results():
    if os.path.isfile(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"runs": [], "summary": {}}


def save_results(results):
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def run_single_doc_question(q, catalog, loader, model):
    """Run a single-document question through the retriever."""
    doc_name = q["target_doc"]
    meta = catalog.find_by_name(doc_name)
    if not meta:
        return {
            "id": q["id"],
            "question": q["question"],
            "error": f"Document {doc_name} not indexed",
            "latency_sec": 0,
        }

    loaded = loader.load(meta)

    start = time.time()
    result = query_document(
        question=q["question"],
        tree_structure=loaded["structure"],
        extraction_result=loaded["extraction"],
        bm25_index=loaded["bm25"],
        model=model,
    )
    latency = time.time() - start

    return {
        "id": q["id"],
        "question": q["question"],
        "target_doc": doc_name,
        "category": q["category"],
        "difficulty": q["difficulty"],
        "complexity": q.get("complexity", "single_hop"),
        "expected_type": q["expected_type"],
        "ground_truth_pages": q.get("ground_truth_pages", []),
        "mode": "single",
        "answer": result.get("answer", ""),
        "confidence": result.get("confidence", "unknown"),
        "source_pages": result.get("source_pages", []),
        "key_figures": result.get("key_figures", []),
        "reasoning": result.get("reasoning", ""),
        "retrieval_details": result.get("retrieval_details", {}),
        "latency_sec": round(latency, 2),
        "has_figures": len(result.get("key_figures", [])) > 0,
        "num_source_pages": len(result.get("source_pages", [])),
        "channels_used": _count_channels(result.get("retrieval_details", {})),
    }


def run_cross_doc_question(q, catalog, loader, model):
    """Run a cross-document question through the multi-retriever."""
    target_docs = q["target_docs"]

    start = time.time()
    result = query_multiple_documents(
        question=q["question"],
        catalog=catalog,
        loader=loader,
        model=model,
        specific_docs=target_docs,
    )
    latency = time.time() - start

    # Extract per-doc metrics
    per_doc_summary = []
    all_source_pages = []
    all_retrieval_details = {"bm25_pages": [], "structure_pages": [], "table_pages": [],
                             "fused_pages": [], "page_rankings": [], "reranked_top5": []}
    for pdr in result.get("per_document_results", []):
        per_doc_summary.append({
            "doc_name": pdr.get("doc_name", ""),
            "confidence": pdr.get("confidence", "unknown"),
            "source_pages": pdr.get("source_pages", []),
            "key_figures": pdr.get("key_figures", []),
            "retrieval_details": pdr.get("retrieval_details", {}),
        })
        all_source_pages.extend(pdr.get("source_pages", []))
        rd = pdr.get("retrieval_details", {})
        for key in all_retrieval_details:
            all_retrieval_details[key].extend(rd.get(key, []))

    return {
        "id": q["id"],
        "question": q["question"],
        "target_docs": target_docs,
        "category": q["category"],
        "difficulty": q["difficulty"],
        "complexity": q.get("complexity", "multi_hop"),
        "expected_type": q["expected_type"],
        "ground_truth_pages": q.get("ground_truth_pages", {}),
        "mode": "cross_doc",
        "answer": result.get("answer", ""),
        "confidence": result.get("confidence", "unknown"),
        "source_pages": all_source_pages,
        "key_figures": result.get("key_figures", []),
        "documents_used": result.get("documents_used", []),
        "per_doc_summary": per_doc_summary,
        "retrieval_details": all_retrieval_details,
        "latency_sec": round(latency, 2),
        "has_figures": len(result.get("key_figures", [])) > 0,
        "num_docs_queried": len(result.get("per_document_results", [])),
    }


def _count_channels(details):
    """Count how many retrieval channels found results."""
    count = 0
    if details.get("bm25_pages"):
        count += 1
    if details.get("structure_pages"):
        count += 1
    if details.get("table_pages"):
        count += 1
    return count


def run_day(day_num, questions_data, catalog, loader, model, dry_run=False):
    """Run all 10 questions for a given day."""
    day_key = f"day_{day_num:02d}"
    day_data = questions_data["days"].get(day_key)

    if not day_data:
        print(f"Error: {day_key} not found in questions.json")
        return None

    print(f"\n{'='*70}")
    print(f"  EVALUATION DAY {day_num} — {day_data['date']}")
    print(f"  5 single-doc + 5 cross-doc questions")
    print(f"{'='*70}\n")

    if dry_run:
        print("  [DRY RUN — questions preview only]\n")
        for i, q in enumerate(day_data["single_doc"], 1):
            print(f"  S{i}. [{q['difficulty']}] {q['question']}")
            print(f"      → {q['target_doc']} ({q['category']})")
        print()
        for i, q in enumerate(day_data["cross_doc"], 1):
            print(f"  C{i}. [{q['difficulty']}] {q['question']}")
            print(f"      → {q['target_docs']} ({q['category']})")
        return None

    day_results = {
        "day": day_num,
        "date": day_data["date"],
        "run_timestamp": datetime.now().isoformat(),
        "single_doc_results": [],
        "cross_doc_results": [],
        "metrics": {},
    }

    # ── Single-document questions ────────────────────────────────────
    print("  --- Single-Document Questions ---\n")
    for i, q in enumerate(day_data["single_doc"], 1):
        print(f"  [{i}/5] {q['id']}: {q['question'][:80]}...")
        result = run_single_doc_question(q, catalog, loader, model)
        day_results["single_doc_results"].append(result)
        conf = result.get("confidence", "?")
        lat = result.get("latency_sec", 0)
        print(f"         → confidence={conf}, latency={lat}s, "
              f"channels={result.get('channels_used', 0)}, "
              f"pages={result.get('num_source_pages', 0)}\n")

    # ── Cross-document questions ─────────────────────────────────────
    print("\n  --- Cross-Document Questions ---\n")
    for i, q in enumerate(day_data["cross_doc"], 1):
        print(f"  [{i}/5] {q['id']}: {q['question'][:80]}...")
        result = run_cross_doc_question(q, catalog, loader, model)
        day_results["cross_doc_results"].append(result)
        conf = result.get("confidence", "?")
        lat = result.get("latency_sec", 0)
        print(f"         → confidence={conf}, latency={lat}s, "
              f"docs_queried={result.get('num_docs_queried', 0)}\n")

    # ── Compute day-level metrics ────────────────────────────────────
    all_results = day_results["single_doc_results"] + day_results["cross_doc_results"]
    day_results["metrics"] = compute_day_metrics(
        day_results["single_doc_results"],
        day_results["cross_doc_results"],
    )

    # Print summary
    m = day_results["metrics"]
    print(f"\n{'='*70}")
    print(f"  DAY {day_num} SUMMARY")
    print(f"{'='*70}")
    print(f"  Total questions:     {m['total_questions']}")
    print(f"  Avg latency:         {m['avg_latency_sec']:.1f}s")
    print(f"  Confidence:          high={m['confidence_high']}, "
          f"medium={m['confidence_medium']}, low={m['confidence_low']}")
    print(f"  With key figures:    {m['with_figures']}/{m['total_questions']}")
    print(f"  Single-doc avg lat:  {m['single_avg_latency']:.1f}s")
    print(f"  Cross-doc avg lat:   {m['cross_avg_latency']:.1f}s")
    if m.get('mrr_at_5') is not None:
        print(f"  MRR@5:               {m['mrr_at_5']:.3f}")
        print(f"  Recall@5:            {m['recall_at_5']:.3f}")
        print(f"  (evaluated on {m['retrieval_questions_evaluated']} questions with ground truth)")
    if m.get('complexity_breakdown'):
        print(f"  Complexity:          {m['complexity_breakdown']}")
    print(f"{'='*70}\n")

    return day_results


def compute_day_metrics(single_results, cross_results):
    """Compute aggregate metrics for a day, including paper-aligned MRR@5 and Recall@5."""
    all_results = single_results + cross_results

    latencies = [r["latency_sec"] for r in all_results]
    confidences = [r.get("confidence", "unknown") for r in all_results]
    single_latencies = [r["latency_sec"] for r in single_results]
    cross_latencies = [r["latency_sec"] for r in cross_results]

    # Channel usage (single-doc only)
    channel_counts = [r.get("channels_used", 0) for r in single_results]

    # ── Retrieval Metrics (Paper §3.4.1): MRR@5, Recall@5 ──────────────
    mrr_scores = []
    recall_scores = []
    for r in single_results:
        gt_pages = r.get("ground_truth_pages", [])
        if not gt_pages:
            continue
        ranked = r.get("retrieval_details", {}).get("page_rankings", [])
        if not ranked:
            ranked = r.get("retrieval_details", {}).get("fused_pages", [])

        # MRR@5: reciprocal rank of first relevant page in top-5
        top5 = ranked[:5]
        rr = 0.0
        for rank_idx, page in enumerate(top5):
            if page in gt_pages:
                rr = 1.0 / (rank_idx + 1)
                break
        mrr_scores.append(rr)

        # Recall@5: fraction of ground truth pages found in top-5
        gt_set = set(gt_pages)
        found = len(gt_set & set(top5))
        recall_scores.append(found / len(gt_set) if gt_set else 0.0)

    mrr_at_5 = round(sum(mrr_scores) / len(mrr_scores), 3) if mrr_scores else None
    recall_at_5 = round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else None

    # By difficulty
    difficulty_conf = {}
    for r in all_results:
        diff = r.get("difficulty", "unknown")
        conf = r.get("confidence", "unknown")
        if diff not in difficulty_conf:
            difficulty_conf[diff] = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
        difficulty_conf[diff][conf] = difficulty_conf[diff].get(conf, 0) + 1

    # By category
    category_conf = {}
    for r in all_results:
        cat = r.get("category", "unknown")
        conf = r.get("confidence", "unknown")
        if cat not in category_conf:
            category_conf[cat] = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
        category_conf[cat][conf] = category_conf[cat].get(conf, 0) + 1

    # By complexity (paper §3.1.2): multi_hop, single_hop, summary
    complexity_conf = {}
    for r in all_results:
        comp = r.get("complexity", "unknown")
        conf = r.get("confidence", "unknown")
        if comp not in complexity_conf:
            complexity_conf[comp] = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
        complexity_conf[comp][conf] = complexity_conf[comp].get(conf, 0) + 1

    return {
        "total_questions": len(all_results),
        "avg_latency_sec": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "min_latency_sec": round(min(latencies), 2) if latencies else 0,
        "max_latency_sec": round(max(latencies), 2) if latencies else 0,
        "single_avg_latency": round(sum(single_latencies) / len(single_latencies), 2) if single_latencies else 0,
        "cross_avg_latency": round(sum(cross_latencies) / len(cross_latencies), 2) if cross_latencies else 0,
        "confidence_high": confidences.count("high"),
        "confidence_medium": confidences.count("medium"),
        "confidence_low": confidences.count("low"),
        "confidence_unknown": confidences.count("unknown"),
        "with_figures": sum(1 for r in all_results if r.get("has_figures")),
        "avg_channels_used": round(sum(channel_counts) / len(channel_counts), 2) if channel_counts else 0,
        # Paper-aligned retrieval metrics (§3.4.1)
        "mrr_at_5": mrr_at_5,
        "recall_at_5": recall_at_5,
        "retrieval_questions_evaluated": len(mrr_scores),
        "difficulty_breakdown": difficulty_conf,
        "category_breakdown": category_conf,
        "complexity_breakdown": complexity_conf,
    }


def main():
    parser = argparse.ArgumentParser(description="Run daily evaluation for PageIndexing RAG")
    parser.add_argument("--day", required=True, help="Day number (1-10) or 'all'")
    parser.add_argument("--dry-run", action="store_true", help="Preview questions without running")
    parser.add_argument("--model", default=None, help="Override LLM model")
    parser.add_argument("--results-dir", default="./results", help="Results directory")
    args = parser.parse_args()

    model = args.model or ConfigLoader().load().model
    print(f"  Model: {model}")

    # Initialize catalog and loader
    catalog = DocumentCatalog(args.results_dir)
    loader = DocumentLoader()

    print(f"  Indexed documents: {[d['name'] for d in catalog.list_documents()]}")

    questions_data = load_questions()

    if args.day.lower() == "all":
        days = range(1, 11)
    elif "-" in args.day:
        start, end = args.day.split("-")
        days = range(int(start), int(end) + 1)
    else:
        days = [int(args.day)]

    results_store = load_results()

    for day_num in days:
        day_result = run_day(day_num, questions_data, catalog, loader, model, dry_run=args.dry_run)
        if day_result:
            # Check if day already exists, replace if so
            existing_idx = None
            for i, r in enumerate(results_store["runs"]):
                if r["day"] == day_num:
                    existing_idx = i
                    break
            if existing_idx is not None:
                results_store["runs"][existing_idx] = day_result
                print(f"  (Replaced existing Day {day_num} results)")
            else:
                results_store["runs"].append(day_result)

            # Update cumulative summary
            results_store["summary"] = compute_cumulative_summary(results_store["runs"])
            save_results(results_store)
            print(f"  Results saved to {RESULTS_PATH}")


def compute_cumulative_summary(runs):
    """Compute overall summary across all completed days, including paper-aligned metrics."""
    all_single = []
    all_cross = []
    for r in runs:
        all_single.extend(r.get("single_doc_results", []))
        all_cross.extend(r.get("cross_doc_results", []))

    all_results = all_single + all_cross
    if not all_results:
        return {}

    latencies = [r["latency_sec"] for r in all_results]
    confidences = [r.get("confidence", "unknown") for r in all_results]

    # Cumulative MRR@5 and Recall@5 (paper §3.4.1)
    mrr_scores = []
    recall_scores = []
    for r in all_single:
        gt_pages = r.get("ground_truth_pages", [])
        if not gt_pages:
            continue
        ranked = r.get("retrieval_details", {}).get("page_rankings", [])
        if not ranked:
            ranked = r.get("retrieval_details", {}).get("fused_pages", [])
        top5 = ranked[:5]
        rr = 0.0
        for rank_idx, page in enumerate(top5):
            if page in gt_pages:
                rr = 1.0 / (rank_idx + 1)
                break
        mrr_scores.append(rr)
        gt_set = set(gt_pages)
        found = len(gt_set & set(top5))
        recall_scores.append(found / len(gt_set) if gt_set else 0.0)

    # Per-complexity breakdown
    complexity_stats = {}
    for r in all_results:
        comp = r.get("complexity", "unknown")
        if comp not in complexity_stats:
            complexity_stats[comp] = {"total": 0, "high": 0, "latencies": []}
        complexity_stats[comp]["total"] += 1
        if r.get("confidence") == "high":
            complexity_stats[comp]["high"] += 1
        complexity_stats[comp]["latencies"].append(r["latency_sec"])

    complexity_summary = {}
    for comp, stats in complexity_stats.items():
        complexity_summary[comp] = {
            "total": stats["total"],
            "high_confidence_rate": round(stats["high"] / stats["total"] * 100, 1) if stats["total"] else 0,
            "avg_latency": round(sum(stats["latencies"]) / len(stats["latencies"]), 2) if stats["latencies"] else 0,
        }

    return {
        "days_completed": len(runs),
        "total_questions_run": len(all_results),
        "overall_avg_latency": round(sum(latencies) / len(latencies), 2),
        "overall_confidence": {
            "high": confidences.count("high"),
            "medium": confidences.count("medium"),
            "low": confidences.count("low"),
            "unknown": confidences.count("unknown"),
        },
        "confidence_rate_high": round(confidences.count("high") / len(confidences) * 100, 1),
        "with_key_figures": sum(1 for r in all_results if r.get("has_figures")),
        "figure_rate": round(sum(1 for r in all_results if r.get("has_figures")) / len(all_results) * 100, 1),
        # Paper-aligned metrics
        "cumulative_mrr_at_5": round(sum(mrr_scores) / len(mrr_scores), 3) if mrr_scores else None,
        "cumulative_recall_at_5": round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else None,
        "retrieval_questions_evaluated": len(mrr_scores),
        "complexity_summary": complexity_summary,
        "last_updated": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    main()
