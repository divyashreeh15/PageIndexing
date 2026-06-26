"""
Bootstrap confidence intervals for FinanceBench metrics.

Computes 95% CIs via 10,000 bootstrap resamples for:
- Answer accuracy, Hit@5, Recall@5, MRR@5
- Per-question-type breakdowns
"""

import json
import os
import random

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
FB_RESULTS = os.path.join(EVAL_DIR, "financebench_results.json")
LLM_JUDGE = os.path.join(EVAL_DIR, "llm_judge_accuracy.json")

N_BOOTSTRAP = 10_000
random.seed(42)


def bootstrap_ci(values, n_boot=N_BOOTSTRAP, ci=0.95):
    """Compute bootstrap confidence interval for the mean."""
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[random.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((1 - ci) / 2 * n_boot)]
    hi = means[int((1 + ci) / 2 * n_boot)]
    return round(lo, 4), round(hi, 4)


def main():
    with open(FB_RESULTS, "r") as f:
        data = json.load(f)
    results = data["results"]

    with open(LLM_JUDGE, "r") as f:
        judge_data = json.load(f)
    verdicts = {e["financebench_id"]: e.get("verdict", "incorrect") for e in judge_data}

    # Per-question binary/continuous metrics
    acc_vals = []
    hit_vals = []
    recall_vals = []
    mrr_vals = []

    for r in results:
        fid = r["financebench_id"]
        acc_vals.append(1.0 if verdicts.get(fid) == "correct" else 0.0)
        hit_vals.append(r.get("hit@5", 0.0))
        recall_vals.append(r.get("recall@5", 0.0))
        mrr_vals.append(r.get("mrr@5", 0.0))

    n = len(results)
    print(f"Bootstrap CIs (n={n}, {N_BOOTSTRAP} resamples, 95% CI)\n")
    print(f"{'Metric':<25} {'Mean':>7} {'95% CI':>18}")
    print("-" * 55)

    metrics = [
        ("Answer Accuracy", acc_vals),
        ("Hit@5", hit_vals),
        ("Recall@5", recall_vals),
        ("MRR@5", mrr_vals),
    ]

    ci_results = {}
    for name, vals in metrics:
        mean = sum(vals) / len(vals)
        lo, hi = bootstrap_ci(vals)
        print(f"{name:<25} {mean:>6.1%} [{lo:.1%}, {hi:.1%}]")
        ci_results[name] = {"mean": round(mean, 4), "ci_lo": lo, "ci_hi": hi}

    # By question type
    print(f"\n{'Type':<20} {'Metric':<15} {'Mean':>7} {'95% CI':>18}")
    print("-" * 65)

    type_data = {}
    for r in results:
        qt = r.get("question_type", "unknown")
        if qt not in type_data:
            type_data[qt] = {"acc": [], "hit": [], "recall": [], "mrr": []}
        fid = r["financebench_id"]
        type_data[qt]["acc"].append(1.0 if verdicts.get(fid) == "correct" else 0.0)
        type_data[qt]["hit"].append(r.get("hit@5", 0.0))
        type_data[qt]["recall"].append(r.get("recall@5", 0.0))
        type_data[qt]["mrr"].append(r.get("mrr@5", 0.0))

    ci_by_type = {}
    for qt in sorted(type_data.keys()):
        td = type_data[qt]
        ci_by_type[qt] = {}
        for mname, vals in [("Accuracy", td["acc"]), ("Hit@5", td["hit"])]:
            mean = sum(vals) / len(vals)
            lo, hi = bootstrap_ci(vals)
            print(f"{qt:<20} {mname:<15} {mean:>6.1%} [{lo:.1%}, {hi:.1%}]")
            ci_by_type[qt][mname] = {"mean": round(mean, 4), "ci_lo": lo, "ci_hi": hi, "n": len(vals)}

    # Save
    output = {
        "n_questions": n,
        "n_bootstrap": N_BOOTSTRAP,
        "confidence_level": 0.95,
        "overall": ci_results,
        "by_type": ci_by_type,
    }
    out_path = os.path.join(EVAL_DIR, "confidence_intervals.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
