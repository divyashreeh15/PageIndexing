"""
LLM-as-a-Judge pairwise evaluation (Paper §3.4.2).

Evaluates answer quality through pairwise comparisons using an LLM judge.
Measures six criteria: accuracy, completeness, clarity, conciseness,
relevance, and style. Computes win rates between two systems.

Usage:
    python evaluation/llm_judge.py --system-a results_a.json --system-b results_b.json
    python evaluation/llm_judge.py --system-a results_a.json --system-b results_b.json --judge-model cerebras/llama3.1-8b
"""

import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pageindexing.llm import llm_completion
from pageindexing.utils import ConfigLoader, extract_json


JUDGE_PROMPT = """You are an expert financial analyst evaluating two answers to a financial question.
Compare Answer A and Answer B across six criteria, then decide which is better overall.

Question: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Evaluate on these criteria (1-5 scale each):
1. **Accuracy**: Are the financial figures and facts correct?
2. **Completeness**: Does the answer address all parts of the question?
3. **Clarity**: Is the answer well-structured and easy to understand?
4. **Conciseness**: Is the answer appropriately detailed without being verbose?
5. **Relevance**: Does the answer directly address what was asked?
6. **Citation**: Does the answer cite specific page numbers or sources?

Return JSON:
{{
    "scores_a": {{"accuracy": N, "completeness": N, "clarity": N, "conciseness": N, "relevance": N, "citation": N}},
    "scores_b": {{"accuracy": N, "completeness": N, "clarity": N, "conciseness": N, "relevance": N, "citation": N}},
    "winner": "A" or "B" or "tie",
    "reasoning": "<brief explanation of why one answer is better>"
}}"""


def judge_pair(question, answer_a, answer_b, model):
    """Compare two answers using LLM-as-a-judge. Returns judgment dict."""
    prompt = JUDGE_PROMPT.format(
        question=question,
        answer_a=answer_a,
        answer_b=answer_b,
    )
    response = llm_completion(model=model, prompt=prompt, max_tokens=1000)
    if not response:
        return {"winner": "tie", "error": "LLM returned empty"}

    result = extract_json(response)
    if isinstance(result, list):
        result = result[0] if result else {}
    if not isinstance(result, dict):
        return {"winner": "tie", "error": "Failed to parse judge response"}
    return result


def run_pairwise_evaluation(results_a, results_b, model, label_a="System A", label_b="System B"):
    """
    Run pairwise evaluation between two sets of results.

    Each results list should contain dicts with at least 'id', 'question', 'answer'.
    Returns evaluation summary with win rates.
    """
    # Build lookup by question ID
    lookup_b = {r["id"]: r for r in results_b}

    judgments = []
    wins = {"A": 0, "B": 0, "tie": 0}
    criteria_totals = {
        "A": {"accuracy": 0, "completeness": 0, "clarity": 0, "conciseness": 0, "relevance": 0, "citation": 0},
        "B": {"accuracy": 0, "completeness": 0, "clarity": 0, "conciseness": 0, "relevance": 0, "citation": 0},
    }
    matched = 0

    for ra in results_a:
        qid = ra["id"]
        rb = lookup_b.get(qid)
        if not rb:
            continue

        matched += 1
        print(f"  Judging {qid}: {ra['question'][:60]}...")

        judgment = judge_pair(ra["question"], ra["answer"], rb["answer"], model)
        judgment["question_id"] = qid
        judgment["question"] = ra["question"]
        judgments.append(judgment)

        winner = judgment.get("winner", "tie")
        if winner in wins:
            wins[winner] += 1
        else:
            wins["tie"] += 1

        # Accumulate criteria scores
        for sys_key, scores_key in [("A", "scores_a"), ("B", "scores_b")]:
            scores = judgment.get(scores_key, {})
            for criterion in criteria_totals[sys_key]:
                criteria_totals[sys_key][criterion] += scores.get(criterion, 0)

        print(f"           → Winner: {winner}")

    # Compute averages
    criteria_avg = {}
    for sys_key in ["A", "B"]:
        criteria_avg[sys_key] = {}
        for criterion, total in criteria_totals[sys_key].items():
            criteria_avg[sys_key][criterion] = round(total / matched, 2) if matched else 0

    total = wins["A"] + wins["B"] + wins["tie"]
    summary = {
        "label_a": label_a,
        "label_b": label_b,
        "total_compared": matched,
        "wins_a": wins["A"],
        "wins_b": wins["B"],
        "ties": wins["tie"],
        "win_rate_a": round(wins["A"] / total * 100, 1) if total else 0,
        "win_rate_b": round(wins["B"] / total * 100, 1) if total else 0,
        "tie_rate": round(wins["tie"] / total * 100, 1) if total else 0,
        "criteria_avg_a": criteria_avg["A"],
        "criteria_avg_b": criteria_avg["B"],
        "judgments": judgments,
        "timestamp": datetime.now().isoformat(),
    }

    return summary


def print_judge_summary(summary):
    """Pretty-print the pairwise evaluation results."""
    print(f"\n{'='*70}")
    print(f"  LLM-AS-A-JUDGE PAIRWISE EVALUATION")
    print(f"{'='*70}")
    print(f"  {summary['label_a']} vs {summary['label_b']}")
    print(f"  Questions compared: {summary['total_compared']}")
    print()
    print(f"  Win Rate {summary['label_a']:>20s}: {summary['win_rate_a']:5.1f}%  ({summary['wins_a']} wins)")
    print(f"  Win Rate {summary['label_b']:>20s}: {summary['win_rate_b']:5.1f}%  ({summary['wins_b']} wins)")
    print(f"  Ties:                       {summary['tie_rate']:5.1f}%  ({summary['ties']} ties)")
    print()
    print(f"  {'Criterion':<15s}  {summary['label_a']:>10s}  {summary['label_b']:>10s}")
    print(f"  {'-'*37}")
    for criterion in ["accuracy", "completeness", "clarity", "conciseness", "relevance", "citation"]:
        sa = summary["criteria_avg_a"].get(criterion, 0)
        sb = summary["criteria_avg_b"].get(criterion, 0)
        marker = " ◄" if sa > sb else (" ►" if sb > sa else "")
        print(f"  {criterion:<15s}  {sa:>10.2f}  {sb:>10.2f}{marker}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge pairwise evaluation")
    parser.add_argument("--system-a", required=True, help="Path to system A results JSON")
    parser.add_argument("--system-b", required=True, help="Path to system B results JSON")
    parser.add_argument("--label-a", default="BM25+PageIndex", help="Label for system A")
    parser.add_argument("--label-b", default="Structure-Only", help="Label for system B")
    parser.add_argument("--judge-model", default=None, help="LLM model for judging")
    parser.add_argument("--output", default=None, help="Output path for judge results")
    args = parser.parse_args()

    model = args.judge_model or ConfigLoader().load().model

    with open(args.system_a, encoding="utf-8") as f:
        data_a = json.load(f)
    with open(args.system_b, encoding="utf-8") as f:
        data_b = json.load(f)

    # Extract results lists (support both flat lists and run-based format)
    if isinstance(data_a, list):
        results_a = data_a
    elif "runs" in data_a:
        results_a = []
        for run in data_a["runs"]:
            results_a.extend(run.get("single_doc_results", []))
            results_a.extend(run.get("cross_doc_results", []))
    else:
        results_a = data_a.get("results", [])

    if isinstance(data_b, list):
        results_b = data_b
    elif "runs" in data_b:
        results_b = []
        for run in data_b["runs"]:
            results_b.extend(run.get("single_doc_results", []))
            results_b.extend(run.get("cross_doc_results", []))
    else:
        results_b = data_b.get("results", [])

    print(f"  Judge model: {model}")
    print(f"  System A ({args.label_a}): {len(results_a)} results")
    print(f"  System B ({args.label_b}): {len(results_b)} results")

    summary = run_pairwise_evaluation(
        results_a, results_b, model,
        label_a=args.label_a, label_b=args.label_b,
    )
    print_judge_summary(summary)

    output_path = args.output or os.path.join(
        os.path.dirname(args.system_a), "judge_results.json"
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    main()
