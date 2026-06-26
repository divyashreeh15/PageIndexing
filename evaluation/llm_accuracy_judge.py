"""
LLM-as-a-Judge for answer accuracy against ground truth.
Evaluates whether each generated answer is correct by comparing to ground truth.
"""
import json, os, sys, time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pageindexing.llm import llm_completion
from pageindexing.utils import extract_json

JUDGE_PROMPT = """You are a strict financial accuracy evaluator. Compare the generated answer against the ground truth answer for correctness.

Question: {question}

Ground Truth Answer: {ground_truth}

Generated Answer: {generated}

Rules:
- CORRECT: The generated answer contains the same key facts/numbers as ground truth (minor phrasing differences OK)
- CORRECT: If the answer gives the right value but with slightly different rounding (e.g., "$4.5B" vs "$4,541M")
- CORRECT: If the answer correctly says yes/no/increased/decreased matching ground truth, even with extra explanation
- INCORRECT: Wrong numbers, wrong direction (increase vs decrease), missing key information
- INCORRECT: If the answer says it cannot find the information or refuses to answer
- INCORRECT: If the answer gives a materially different value

Respond with ONLY a JSON object on a single line, verdict first:
{{"verdict": "correct", "reason": "..."}} or {{"verdict": "incorrect", "reason": "..."}}"""


def judge_answer(question, ground_truth, generated, model="gemini/gemini-2.5-flash"):
    import re as _re
    prompt = JUDGE_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        generated=generated,
    )
    response = llm_completion(model=model, prompt=prompt, max_tokens=500)
    if not response:
        return {"verdict": "incorrect", "reason": "LLM returned empty"}
    
    # Try multiple parse strategies
    # 1. Try regex first (most reliable for our format)
    m = _re.search(r'"verdict"\s*:\s*"(correct|incorrect)"', response)
    if m:
        verdict = m.group(1)
        reason_m = _re.search(r'"reason"\s*:\s*"([^"]*)"', response)
        reason = reason_m.group(1) if reason_m else ""
        return {"verdict": verdict, "reason": reason}
    
    # 2. Try extract_json
    result = extract_json(response)
    if isinstance(result, list):
        result = result[0] if result else {}
    if isinstance(result, dict) and "verdict" in result:
        return result
    
    # 2. Try regex for verdict field
    m = _re.search(r'"verdict"\s*:\s*"(correct|incorrect)"', response)
    if m:
        verdict = m.group(1)
        reason_m = _re.search(r'"reason"\s*:\s*"([^"]*)"', response)
        reason = reason_m.group(1) if reason_m else ""
        return {"verdict": verdict, "reason": reason}
    
    # 3. Simple keyword fallback
    resp_lower = response.lower()
    if '"correct"' in resp_lower and '"incorrect"' not in resp_lower:
        return {"verdict": "correct", "reason": "parsed from text"}
    if "incorrect" in resp_lower:
        return {"verdict": "incorrect", "reason": "parsed from text"}
    if "correct" in resp_lower:
        return {"verdict": "correct", "reason": "parsed from text"}
    
    return {"verdict": "incorrect", "reason": "Failed to parse judge response"}


def main():
    data = json.load(open("financebench_results.json"))
    results = data["results"]
    
    output_file = "llm_judge_accuracy.json"
    
    # Resume support
    judged = []
    if os.path.exists(output_file):
        judged = json.load(open(output_file))
        print(f"Resuming from {len(judged)} previously judged answers")
    
    judged_ids = {j["financebench_id"] for j in judged}
    remaining = [r for r in results if r["financebench_id"] not in judged_ids]
    
    print(f"Total: {len(results)}, Already judged: {len(judged)}, Remaining: {len(remaining)}")
    
    correct = sum(1 for j in judged if j["verdict"] == "correct")
    total_judged = len(judged)
    
    for i, r in enumerate(remaining):
        question = r["question"]
        gt = r["ground_truth_answer"]
        gen = r.get("generated_answer", "")
        
        if not gen or gen == "[skipped]":
            judgment = {"verdict": "incorrect", "reason": "No answer generated"}
        else:
            judgment = judge_answer(question, gt, gen)
        
        entry = {
            "financebench_id": r["financebench_id"],
            "company": r["company"],
            "question_type": r["question_type"],
            "question": question[:100],
            "ground_truth": str(gt)[:100],
            "generated": str(gen)[:100],
            "verdict": judgment.get("verdict", "incorrect"),
            "reason": judgment.get("reason", ""),
        }
        judged.append(entry)
        total_judged += 1
        
        if judgment.get("verdict") == "correct":
            correct += 1
        
        # Print progress
        print(f"  [{total_judged}/{len(results)}] {r['financebench_id'][:20]} — {judgment['verdict'].upper()} "
              f"(running: {correct}/{total_judged} = {correct/total_judged*100:.1f}%)")
        
        # Save every 10
        if total_judged % 10 == 0:
            json.dump(judged, open(output_file, "w"), indent=2)
        
        time.sleep(0.3)  # Rate limit
    
    # Final save
    json.dump(judged, open(output_file, "w"), indent=2)
    
    # Summary
    correct = sum(1 for j in judged if j["verdict"] == "correct")
    print(f"\n{'='*60}")
    print(f"  LLM JUDGE ANSWER ACCURACY")
    print(f"{'='*60}")
    print(f"  Correct: {correct}/{len(judged)} = {correct/len(judged)*100:.1f}%")
    
    # By type
    from collections import defaultdict
    by_type = defaultdict(list)
    for j in judged:
        by_type[j["question_type"]].append(j)
    
    print(f"\n  By Question Type:")
    for qtype in sorted(by_type.keys()):
        qs = by_type[qtype]
        c = sum(1 for q in qs if q["verdict"] == "correct")
        print(f"    {qtype:25s}  {c}/{len(qs)} = {c/len(qs)*100:.1f}%")
    
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
