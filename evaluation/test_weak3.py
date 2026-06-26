"""Test the 3 weak batch-1 answers with retrieval fixes."""
import sys, time
sys.path.insert(0, '.')

from evaluation.run_financebench import load_indexes
from pageindexing.retriever import query_document

MODEL = "gemini/gemini-2.5-flash"

cases = [
    {
        "id": "financebench_id_03069",
        "doc": "AMD_2015_10K",
        "question": "According to the details clearly outlined within the P&L statement and the statement of cash flows, what is the FY2015 depreciation and amortization (D&A from cash flow statement) % margin for AMD?",
        "gt": "4.2%",
        "gt_pages": [56, 60],
    },
    {
        "id": "financebench_id_01028",
        "doc": "AMERICANEXPRESS_2022_10K",
        "question": "What are the geographies that American Express primarily operates in as of 2022?",
        "gt": "United States, EMEA, APAC, and LACC",
        "gt_pages": [155],
    },
    {
        "id": "financebench_id_01964",
        "doc": "AMERICANEXPRESS_2022_10K",
        "question": "What was the largest liability in American Express's Balance Sheet in 2022?",
        "gt": "Customer deposits",
        "gt_pages": [98],
    },
]

for case in cases:
    print(f"\n{'='*80}")
    print(f"TESTING: {case['id']}")
    print(f"Q: {case['question'][:100]}")
    print(f"GT: {case['gt']} (pages {case['gt_pages']})")
    print(f"{'='*80}")

    indexes = load_indexes(case["doc"])
    if not indexes:
        print(f"  ERROR: No index for {case['doc']}")
        continue

    t0 = time.time()
    result = query_document(
        question=case["question"],
        tree_structure=indexes["structure"],
        extraction_result=indexes["extraction"],
        bm25_index=indexes["bm25"],
        model=MODEL,
        use_cross_encoder=False,
    )
    elapsed = time.time() - t0

    answer = result.get("answer", "")
    conf = result.get("confidence", "?")
    source_pages = result.get("source_pages", [])
    details = result.get("retrieval_details", {})
    reranked = details.get("reranked_top5", [])
    protected = details.get("protected_pages", [])

    # Check if GT pages are in retrieved set
    gt_set = set(case["gt_pages"])
    retrieved_set = set(reranked)
    gt_found = gt_set & retrieved_set

    print(f"\n  Time: {elapsed:.1f}s | Confidence: {conf}")
    print(f"  Protected: {protected}")
    print(f"  Top-5: {reranked}")
    print(f"  GT pages found in top-5: {gt_found} ({'YES' if gt_found else 'MISS'})")
    print(f"  Answer: {answer[:250]}")
    print()

    # Quick verdict
    gt_lower = case["gt"].lower()
    ans_lower = answer.lower()
    if any(word in ans_lower for word in gt_lower.split()):
        print(f"  VERDICT: Answer mentions GT keywords - IMPROVED")
    elif 'cannot' in ans_lower or 'unable' in ans_lower:
        print(f"  VERDICT: Still hedging - NEEDS WORK")
    else:
        print(f"  VERDICT: Check manually")
