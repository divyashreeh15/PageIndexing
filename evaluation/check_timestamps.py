"""Check which result set is most recent and reconcile."""
import json, os
from datetime import datetime

# File modification times
fb_stat = os.path.getmtime('financebench_results.json')
print(f"financebench_results.json modified: {datetime.fromtimestamp(fb_stat)}")

doc_stat = os.path.getmtime('financebench_by_doc/3M_2018_10K.json')
print(f"financebench_by_doc/3M_2018_10K.json modified: {datetime.fromtimestamp(doc_stat)}")

# Check metadata
data = json.load(open('financebench_results.json'))
meta = data['metadata']
print(f"\nfinancebench_results.json:")
print(f"  timestamp: {meta.get('timestamp')}")
print(f"  model: {meta.get('model')}")

# Check per-doc
doc_data = json.load(open('financebench_by_doc/3M_2018_10K.json'))
print(f"\nper-doc file keys: {list(doc_data.keys())}")
if 'metadata' in doc_data:
    print(f"  metadata: {doc_data['metadata']}")
if 'run_timestamp' in doc_data:
    print(f"  run_timestamp: {doc_data['run_timestamp']}")

# Compare first question between both sources
fb_q0 = data['results'][0]
doc_q0 = doc_data['questions'][0]
print(f"\nSame question? {fb_q0['financebench_id'] == doc_q0['financebench_id']}")
print(f"\nfinancebench_results.json answer: {fb_q0['generated_answer'][:100]}")
print(f"per-doc answer: {doc_q0['generated_answer'][:100]}")
print(f"\nfinancebench_results.json recall@5: {fb_q0['recall@5']}")
print(f"per-doc recall@5: {doc_q0['recall@5']}")
print(f"\nfinancebench_results.json confidence: {fb_q0['confidence']}")
print(f"per-doc confidence: {doc_q0['confidence']}")

# Now compute overall from financebench_results.json properly
results = data['results']
r5 = [r['recall@5'] for r in results if r.get('recall@5') is not None]
pa = [r['page_accuracy'] for r in results if r.get('page_accuracy') is not None]
h5 = [r['hit@5'] for r in results if r.get('hit@5') is not None]
m5 = [r['mrr@5'] for r in results if r.get('mrr@5') is not None]

# Some might be 0 vs None
r5_non_zero = [x for x in r5 if x > 0]
print(f"\nfinancebench_results.json:")
print(f"  Total results: {len(results)}")
print(f"  With recall@5 value: {len(r5)}")
print(f"  With non-zero recall@5: {len(r5_non_zero)}")
print(f"  Overall Recall@5: {sum(r5)/len(r5):.4f}" if r5 else "  No recall values")
print(f"  Overall Hit@5: {sum(h5)/len(h5):.4f}" if h5 else "  No hit values")
print(f"  Overall MRR@5: {sum(m5)/len(m5):.4f}" if m5 else "  No MRR values")
print(f"  Overall PageAcc: {sum(pa)/len(pa):.4f}" if pa else "  No PA values")
