"""Check what the LLM is actually returning for failed questions."""
import json

with open('evaluation/financebench_results.json') as f:
    data = json.load(f)

results = data['results']
failed = [r for r in results if r.get('generated_answer') == 'Unable to parse answer.']

# Check if there are raw responses stored somewhere
print("=== SAMPLE FAILED ENTRIES (full) ===")
for r in failed[:3]:
    print(json.dumps(r, indent=2, default=str)[:2000])
    print("\n" + "="*80 + "\n")

# Check working ones - what does their generated_answer look like
worked = [r for r in results if r.get('generated_answer') and r.get('generated_answer') not in ('Unable to parse answer.', '[skipped]')]
print("\n=== SAMPLE WORKING ENTRIES ===")
for r in worked[:2]:
    print(f"ID: {r['financebench_id']}")
    print(f"Answer: {r['generated_answer'][:200]}")
    print(f"Confidence: {r.get('confidence')}")
    print()

# Check the actual questions that fail - are they more complex?
print("\n=== ALL FAILED QUESTIONS ===")
for r in failed:
    print(f"{r['financebench_id']} [{r.get('question_reasoning', 'N/A')}]")
    print(f"  Q: {r['question'][:150]}")
    print(f"  Ground truth: {r.get('ground_truth_answer', 'N/A')[:100]}")
    print()
