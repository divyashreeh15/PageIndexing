"""
FinanceBench standard benchmark evaluation for PageIndexing.

Runs all 150 FinanceBench questions through the vectorless RAG pipeline
and computes standard metrics:
- Page Accuracy (exact page match, zero-indexed comparison)
- Recall@5 (ground truth page in top-5 retrieved)
- MRR@5 (Mean Reciprocal Rank)
- Answer accuracy (optional, via LLM judge)

Usage:
    python evaluation/run_financebench.py                     # Run all
    python evaluation/run_financebench.py --limit 10          # First 10 only
    python evaluation/run_financebench.py --skip-answer       # Retrieval only
    python evaluation/run_financebench.py --resume            # Skip already done
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pageindexing.retriever import query_document
from pageindexing.bm25_index import BM25Index
from pageindexing.dense_index import DenseIndex
from pageindexing.utils import ConfigLoader

EVAL_DIR = os.path.join(ROOT, "evaluation")
FB_DATA = os.path.join(EVAL_DIR, "financebench_open_source.jsonl")
FB_RESULTS = os.path.join(EVAL_DIR, "financebench_results.json")
FB_PER_DOC_DIR = os.path.join(EVAL_DIR, "financebench_by_doc")
RESULTS_DIR = os.path.join(ROOT, "results")


def load_questions():
    """Load FinanceBench questions from JSONL."""
    questions = []
    with open(FB_DATA, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def save_per_doc_result(entry):
    """Save each question result to a per-document JSON file."""
    os.makedirs(FB_PER_DOC_DIR, exist_ok=True)
    doc_name = entry.get("doc_name", "unknown")
    doc_path = os.path.join(FB_PER_DOC_DIR, f"{doc_name}.json")

    # Load existing per-doc results
    if os.path.isfile(doc_path):
        with open(doc_path, "r", encoding="utf-8") as f:
            doc_data = json.load(f)
    else:
        doc_data = {"doc_name": doc_name, "questions": []}

    # Avoid duplicates
    existing_ids = {q["financebench_id"] for q in doc_data["questions"]}
    if entry.get("financebench_id") not in existing_ids:
        doc_data["questions"].append(entry)

    # Compute per-doc metrics
    evaluated = [q for q in doc_data["questions"] if not q.get("skipped")]
    if evaluated:
        n = len(evaluated)
        doc_data["metrics"] = {
            "n_questions": n,
            "page_accuracy": round(sum(q["page_accuracy"] for q in evaluated) / n, 4),
            "recall@5": round(sum(q["recall@5"] for q in evaluated) / n, 4),
            "mrr@5": round(sum(q["mrr@5"] for q in evaluated) / n, 4),
            "hit@5": round(sum(q["hit@5"] for q in evaluated) / n, 4),
        }

    with open(doc_path, "w", encoding="utf-8") as f:
        json.dump(doc_data, f, indent=2, ensure_ascii=False)


def load_indexes(doc_name):
    """Load structure, extraction, and BM25 indexes for a document."""
    structure_path = os.path.join(RESULTS_DIR, f"{doc_name}_structure.json")
    tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
    bm25_path = os.path.join(RESULTS_DIR, f"{doc_name}_bm25.json")

    for p in [structure_path, tables_path, bm25_path]:
        if not os.path.isfile(p):
            return None

    with open(structure_path, "r", encoding="utf-8") as f:
        structure_data = json.load(f)
    with open(tables_path, "r", encoding="utf-8") as f:
        extraction = json.load(f)

    bm25 = BM25Index.load(bm25_path)

    # Dense channel disabled — 0% contribution in FinanceBench eval
    dense_index = None

    # Normalize structure to list
    tree_structure = structure_data.get("structure", structure_data)
    if not isinstance(tree_structure, list):
        tree_structure = [tree_structure]

    # Load or generate extractive page summaries (zero cost)
    from pageindexing.page_summaries import load_summaries, generate_extractive_summaries, save_summaries
    summary_path = os.path.join(RESULTS_DIR, f"{doc_name}_summaries.json")
    summaries = load_summaries(summary_path)
    if not summaries:
        summaries = generate_extractive_summaries(extraction)
        if summaries:
            save_summaries(summaries, summary_path)

    return {
        "structure": tree_structure,
        "extraction": extraction,
        "bm25": bm25,
        "dense": dense_index,
        "summaries": summaries,
    }


def get_ground_truth_pages(question_data):
    """
    Extract ground truth page numbers from FinanceBench evidence.

    FinanceBench uses ZERO-indexed page numbers.
    Our system uses ONE-indexed page numbers.
    We convert FinanceBench pages to 1-indexed for comparison.
    """
    gt_pages = set()
    for ev in question_data.get("evidence", []):
        page_num = ev.get("evidence_page_num")
        if page_num is not None:
            gt_pages.add(page_num + 1)  # Convert 0-indexed → 1-indexed
    return sorted(gt_pages)


def compute_retrieval_metrics(retrieved_pages, gt_pages, k=5):
    """
    Compute retrieval metrics.

    Args:
        retrieved_pages: ordered list of retrieved page numbers (1-indexed)
        gt_pages: set/list of ground truth page numbers (1-indexed)
        k: cutoff for top-k metrics

    Returns dict with page_accuracy, recall_at_k, mrr_at_k
    """
    top_k = retrieved_pages[:k]
    gt_set = set(gt_pages)

    # Page Accuracy: is the #1 retrieved page a ground truth page?
    page_accuracy = 1.0 if top_k and top_k[0] in gt_set else 0.0

    # Recall@K: fraction of ground truth pages found in top-k
    if gt_set:
        found = len(gt_set & set(top_k))
        recall_at_k = found / len(gt_set)
    else:
        recall_at_k = 0.0

    # MRR@K: reciprocal rank of first correct page in top-k
    mrr = 0.0
    for i, p in enumerate(top_k):
        if p in gt_set:
            mrr = 1.0 / (i + 1)
            break

    # Hit@K: any ground truth page in top-k?
    hit_at_k = 1.0 if gt_set & set(top_k) else 0.0

    return {
        "page_accuracy": page_accuracy,
        f"recall@{k}": recall_at_k,
        f"mrr@{k}": mrr,
        f"hit@{k}": hit_at_k,
    }


def run_question(q, model, skip_answer=False):
    """Run a single FinanceBench question through the pipeline."""
    doc_name = q["doc_name"]

    indexes = load_indexes(doc_name)
    if indexes is None:
        return {
            "financebench_id": q["financebench_id"],
            "doc_name": doc_name,
            "error": f"Document {doc_name} not indexed",
            "skipped": True,
        }

    gt_pages = get_ground_truth_pages(q)

    start = time.time()
    result = query_document(
        question=q["question"],
        tree_structure=indexes["structure"],
        extraction_result=indexes["extraction"],
        bm25_index=indexes["bm25"],
        model=model,
        use_cross_encoder=False,
        skip_answer=skip_answer,
        dense_index=indexes.get("dense"),
        page_summaries=indexes.get("summaries"),
    )
    latency = time.time() - start

    # Get the final ranked pages (top-5 = reranked_top5, rest from page_rankings)
    retrieval_details = result.get("retrieval_details", {})
    reranked_top5 = retrieval_details.get("reranked_top5", [])
    page_rankings = retrieval_details.get("page_rankings", [])
    # Use reranked_top5 as our retrieval output, fall back to page_rankings
    retrieved_pages = reranked_top5 if reranked_top5 else page_rankings[:5]

    metrics = compute_retrieval_metrics(retrieved_pages, gt_pages, k=5)

    entry = {
        "financebench_id": q["financebench_id"],
        "company": q["company"],
        "doc_name": doc_name,
        "question": q["question"],
        "question_type": q["question_type"],
        "question_reasoning": q["question_reasoning"],
        "ground_truth_answer": q["answer"],
        "ground_truth_pages": gt_pages,
        "retrieved_pages_top5": retrieved_pages[:5],
        "all_retrieved_pages": retrieved_pages[:10],
        "generated_answer": result.get("answer", "") if not skip_answer else "[skipped]",
        "confidence": result.get("confidence", "unknown"),
        "bm25_pages": retrieval_details.get("bm25_pages", []),
        "table_pages": retrieval_details.get("table_pages", []),
        "structure_pages": retrieval_details.get("structure_pages", []),
        "protected_pages": retrieval_details.get("protected_pages", []),
        **metrics,
        "latency_sec": round(latency, 2),
        "skipped": False,
    }

    return entry


def compute_aggregate_metrics(results):
    """Compute aggregate metrics across all evaluated questions."""
    evaluated = [r for r in results if not r.get("skipped", False)]
    if not evaluated:
        return {}

    n = len(evaluated)

    # Overall metrics
    page_acc = sum(r["page_accuracy"] for r in evaluated) / n
    recall5 = sum(r["recall@5"] for r in evaluated) / n
    mrr5 = sum(r["mrr@5"] for r in evaluated) / n
    hit5 = sum(r["hit@5"] for r in evaluated) / n
    avg_latency = sum(r["latency_sec"] for r in evaluated) / n

    # By question type
    by_type = {}
    for r in evaluated:
        qt = r.get("question_type", "unknown")
        if qt not in by_type:
            by_type[qt] = []
        by_type[qt].append(r)

    type_metrics = {}
    for qt, items in by_type.items():
        m = len(items)
        type_metrics[qt] = {
            "count": m,
            "page_accuracy": round(sum(r["page_accuracy"] for r in items) / m, 4),
            "recall@5": round(sum(r["recall@5"] for r in items) / m, 4),
            "mrr@5": round(sum(r["mrr@5"] for r in items) / m, 4),
            "hit@5": round(sum(r["hit@5"] for r in items) / m, 4),
        }

    # By question reasoning
    by_reasoning = {}
    for r in evaluated:
        qr = r.get("question_reasoning", "unknown")
        if qr not in by_reasoning:
            by_reasoning[qr] = []
        by_reasoning[qr].append(r)

    reasoning_metrics = {}
    for qr, items in by_reasoning.items():
        m = len(items)
        reasoning_metrics[qr] = {
            "count": m,
            "page_accuracy": round(sum(r["page_accuracy"] for r in items) / m, 4),
            "recall@5": round(sum(r["recall@5"] for r in items) / m, 4),
            "mrr@5": round(sum(r["mrr@5"] for r in items) / m, 4),
            "hit@5": round(sum(r["hit@5"] for r in items) / m, 4),
        }

    return {
        "total_questions": len(results),
        "evaluated": n,
        "skipped": len(results) - n,
        "overall": {
            "page_accuracy": round(page_acc, 4),
            "recall@5": round(recall5, 4),
            "mrr@5": round(mrr5, 4),
            "hit@5": round(hit5, 4),
            "avg_latency_sec": round(avg_latency, 2),
        },
        "by_question_type": type_metrics,
        "by_question_reasoning": reasoning_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="FinanceBench evaluation")
    parser.add_argument("--limit", type=int, help="Run only first N questions")
    parser.add_argument("--skip-answer", action="store_true",
                        help="Skip answer generation (retrieval metrics only)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip questions already in results file")
    parser.add_argument("--model", type=str, help="Override LLM model")
    args = parser.parse_args()

    config = ConfigLoader().load()
    model = args.model or getattr(config, "model", "gemini/gemini-2.5-flash")

    questions = load_questions()
    print(f"Loaded {len(questions)} FinanceBench questions")
    print(f"Model: {model}")

    # Load existing results for resume
    done_ids = set()
    existing_results = []
    if args.resume and os.path.isfile(FB_RESULTS):
        with open(FB_RESULTS, "r", encoding="utf-8") as f:
            saved = json.load(f)
        existing_results = saved.get("results", [])
        done_ids = {r["financebench_id"] for r in existing_results if not r.get("skipped")}
        print(f"Resuming: {len(done_ids)} already complete")

    if args.limit:
        questions = questions[:args.limit]

    # Filter to questions not yet done
    to_run = [q for q in questions if q["financebench_id"] not in done_ids]
    print(f"Will evaluate: {len(to_run)} questions\n")

    results = list(existing_results)
    successes, skipped, errors = 0, 0, 0
    total_start = time.time()

    for i, q in enumerate(to_run, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(to_run)}] {q['financebench_id']} — {q['company']}")
        print(f"  Q: {q['question'][:100]}...")
        print(f"  Doc: {q['doc_name']}")

        try:
            entry = run_question(q, model, skip_answer=args.skip_answer)
            results.append(entry)

            if entry.get("skipped"):
                print(f"  SKIPPED: {entry.get('error', 'unknown')}")
                skipped += 1
            else:
                gt = entry["ground_truth_pages"]
                top5 = entry["retrieved_pages_top5"]
                print(f"  GT pages: {gt}")
                print(f"  Top-5:    {top5}")
                print(f"  PageAcc={entry['page_accuracy']:.0f}  "
                      f"Recall@5={entry['recall@5']:.2f}  "
                      f"MRR@5={entry['mrr@5']:.2f}  "
                      f"({entry['latency_sec']:.1f}s)")
                successes += 1

            # Save per-document result
            save_per_doc_result(entry)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "financebench_id": q["financebench_id"],
                "doc_name": q["doc_name"],
                "error": str(e),
                "skipped": True,
            })
            errors += 1

        # Save incrementally every 5 questions
        if i % 5 == 0 or i == len(to_run):
            summary = compute_aggregate_metrics(results)
            output = {
                "metadata": {
                    "timestamp": datetime.now().isoformat(),
                    "model": model,
                    "total_questions": len(questions),
                    "skip_answer": args.skip_answer,
                },
                "summary": summary,
                "results": results,
            }
            with open(FB_RESULTS, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

    total_elapsed = time.time() - total_start

    # Final summary
    summary = compute_aggregate_metrics(results)
    print(f"\n\n{'='*60}")
    print(f"  FINANCEBENCH EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"  Evaluated: {successes}, Skipped: {skipped}, Errors: {errors}")
    print(f"  Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    if summary.get("overall"):
        o = summary["overall"]
        print(f"\n  RETRIEVAL METRICS (n={summary['evaluated']}):")
        print(f"    Page Accuracy:  {o['page_accuracy']:.4f} ({o['page_accuracy']*100:.1f}%)")
        print(f"    Recall@5:       {o['recall@5']:.4f} ({o['recall@5']*100:.1f}%)")
        print(f"    MRR@5:          {o['mrr@5']:.4f}")
        print(f"    Hit@5:          {o['hit@5']:.4f} ({o['hit@5']*100:.1f}%)")
        print(f"    Avg latency:    {o['avg_latency_sec']:.2f}s")

        if summary.get("by_question_type"):
            print(f"\n  BY QUESTION TYPE:")
            for qt, m in summary["by_question_type"].items():
                print(f"    {qt:25s}  n={m['count']:3d}  "
                      f"PageAcc={m['page_accuracy']:.3f}  "
                      f"R@5={m['recall@5']:.3f}  "
                      f"MRR={m['mrr@5']:.3f}")

        if summary.get("by_question_reasoning"):
            print(f"\n  BY REASONING TYPE:")
            for qr, m in summary["by_question_reasoning"].items():
                label = qr if qr else "unknown"
                print(f"    {label:40s}  n={m['count']:3d}  "
                      f"PageAcc={m['page_accuracy']:.3f}  "
                      f"R@5={m['recall@5']:.3f}")

    # Comparison baselines
    print(f"\n  COMPARISON BASELINES:")
    print(f"    Yepes et al. (2024):  Page Acc = 84.4%")
    print(f"    Lumer et al. (base):  MRR@5 = 0.750")
    print(f"    GPT-4-Turbo + RAG:    Answer Acc = ~19%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
