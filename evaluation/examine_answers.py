"""Examine per-doc answers."""
import json

data = json.load(open('financebench_by_doc/3M_2018_10K.json'))
for q in data['questions'][:2]:
    print(f"Q: {q['question'][:80]}")
    print(f"GT: {q['ground_truth_answer']}")
    print(f"Answer: {q['generated_answer'][:250]}")
    print(f"Confidence: {q['confidence']}")
    print()

# Also from main results
main = json.load(open('financebench_results.json'))
for r in main['results'][:2]:
    print(f"[MAIN] Q: {r['question'][:80]}")
    print(f"[MAIN] GT: {r['ground_truth_answer']}")
    print(f"[MAIN] Answer: {r['generated_answer'][:250]}")
    print(f"[MAIN] Confidence: {r['confidence']}")
    print()

# Check Amazon
data2 = json.load(open('financebench_by_doc/AMAZON_2017_10K.json'))
for q in data2['questions']:
    print(f"Q: {q['question'][:80]}")
    print(f"GT: {q['ground_truth_answer']}")
    print(f"Answer: {q['generated_answer'][:250]}")
    print(f"Confidence: {q['confidence']}")
    print()
