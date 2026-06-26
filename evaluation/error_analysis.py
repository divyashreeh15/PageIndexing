"""
Error Analysis of FinanceBench failures.

Categorizes the 44 incorrect answers into failure modes:
1. Retrieval failure: ground truth page NOT in top-5 retrieved
2. Generation failure: correct page retrieved but LLM gave wrong answer
3. Refusal: system refused to answer
4. Partial/ambiguous: answer partially correct or ground truth ambiguous
"""

import json
import os

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
FB_RESULTS = os.path.join(EVAL_DIR, "financebench_results.json")
LLM_JUDGE = os.path.join(EVAL_DIR, "llm_judge_accuracy.json")


def main():
    with open(FB_RESULTS, "r") as f:
        data = json.load(f)
    results = data["results"]

    # Load judge verdicts
    with open(LLM_JUDGE, "r") as f:
        judge_data = json.load(f)
    verdicts = {e["financebench_id"]: e for e in judge_data}

    # Categorize failures
    failures = []
    for r in results:
        fid = r["financebench_id"]
        v = verdicts.get(fid)
        if not v or v.get("verdict") == "correct":
            continue
        failures.append({**r, "judge_reason": v.get("reason", "")})

    print(f"Total failures: {len(failures)}\n")

    # Categorize
    retrieval_fail = []  # GT page not in top-5
    generation_fail = []  # GT page in top-5 but wrong answer
    refusal = []  # System refused
    
    for f in failures:
        gt_pages = set(f.get("ground_truth_pages", []))
        top5 = set(f.get("retrieved_pages_top5", []))
        answer = f.get("generated_answer", "").lower()
        confidence = f.get("confidence", "")

        # Check for refusal
        refusal_phrases = [
            "cannot find", "unable to find", "not found in",
            "cannot determine", "unable to determine",
            "i cannot", "i don't have", "not available",
            "does not contain", "no information",
        ]
        is_refusal = any(phrase in answer for phrase in refusal_phrases)
        if is_refusal or confidence == "refused":
            refusal.append(f)
        elif gt_pages & top5:
            generation_fail.append(f)
        else:
            retrieval_fail.append(f)

    print(f"{'Category':<30} {'Count':>5} {'%':>6}")
    print("-" * 45)
    print(f"{'Retrieval failure':<30} {len(retrieval_fail):>5} {len(retrieval_fail)/len(failures)*100:>5.1f}%")
    print(f"{'Generation failure':<30} {len(generation_fail):>5} {len(generation_fail)/len(failures)*100:>5.1f}%")
    print(f"{'Refusal':<30} {len(refusal):>5} {len(refusal)/len(failures)*100:>5.1f}%")

    # Breakdown by question type
    print("\n\n=== FAILURES BY QUESTION TYPE ===")
    type_counts = {}
    for f in failures:
        qt = f.get("question_type", "unknown")
        type_counts[qt] = type_counts.get(qt, 0) + 1
    for qt, count in sorted(type_counts.items()):
        print(f"  {qt}: {count}")

    # Show retrieval failure details
    print(f"\n\n=== RETRIEVAL FAILURES ({len(retrieval_fail)}) ===")
    print("(GT page not in top-5 retrieved)")
    for f in retrieval_fail[:10]:
        gt = f.get("ground_truth_pages", [])
        top5 = f.get("retrieved_pages_top5", [])
        print(f"\n  Q: {f['question'][:80]}...")
        print(f"  GT pages: {gt} | Retrieved: {top5}")
        print(f"  Doc: {f['doc_name']}")
        # Check if GT is in ALL retrieved pages (beyond top 5)
        all_pages = set(f.get("all_retrieved_pages", []))
        if set(gt) & all_pages:
            print(f"  NOTE: GT page found in extended results (beyond top-5)")

    # Show generation failure details
    print(f"\n\n=== GENERATION FAILURES ({len(generation_fail)}) ===")
    print("(Correct page retrieved but wrong answer)")
    for f in generation_fail[:10]:
        print(f"\n  Q: {f['question'][:80]}...")
        print(f"  GT answer: {f['ground_truth_answer'][:60]}...")
        print(f"  Our answer: {f['generated_answer'][:60]}...")
        print(f"  Judge: {f['judge_reason'][:80]}")

    # Show refusals
    print(f"\n\n=== REFUSALS ({len(refusal)}) ===")
    for f in refusal[:10]:
        print(f"\n  Q: {f['question'][:80]}...")
        print(f"  Answer: {f['generated_answer'][:80]}...")
        print(f"  GT pages: {f.get('ground_truth_pages', [])} | Retrieved: {f.get('retrieved_pages_top5', [])}")

    # Summary stats
    print("\n\n=== SUMMARY ===")
    total_q = len(results)
    print(f"Total questions:       {total_q}")
    print(f"Correct:               {total_q - len(failures)} ({(total_q-len(failures))/total_q:.1%})")
    print(f"Incorrect:             {len(failures)} ({len(failures)/total_q:.1%})")
    print(f"  - Retrieval failure: {len(retrieval_fail)} ({len(retrieval_fail)/total_q:.1%})")
    print(f"  - Generation failure:{len(generation_fail)} ({len(generation_fail)/total_q:.1%})")
    print(f"  - Refusal:           {len(refusal)} ({len(refusal)/total_q:.1%})")

    # Save
    output = {
        "total_questions": total_q,
        "correct": total_q - len(failures),
        "incorrect": len(failures),
        "breakdown": {
            "retrieval_failure": len(retrieval_fail),
            "generation_failure": len(generation_fail),
            "refusal": len(refusal),
        },
        "by_type": type_counts,
        "retrieval_failures": [
            {"id": f["financebench_id"], "question": f["question"][:100],
             "doc": f["doc_name"], "gt_pages": f.get("ground_truth_pages"),
             "retrieved": f.get("retrieved_pages_top5")}
            for f in retrieval_fail
        ],
        "generation_failures": [
            {"id": f["financebench_id"], "question": f["question"][:100],
             "gt_answer": f.get("ground_truth_answer", "")[:100],
             "our_answer": f.get("generated_answer", "")[:100],
             "reason": f.get("judge_reason", "")}
            for f in generation_fail
        ],
    }
    out_path = os.path.join(EVAL_DIR, "error_analysis.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
