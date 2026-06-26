"""
Mini-eval: test BAAI/bge-large-en-v1.5 encoder on the 10 previously-failed questions.
Deletes old MiniLM dense indexes for those docs, rebuilds with BGE, re-answers, re-judges.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
DOCS_DIR = os.path.join(ROOT, "documents", "pdfs")

TEST_IDS = [
    "financebench_id_04672",
    "financebench_id_02987",
    "financebench_id_00540",
    "financebench_id_08286",
    "financebench_id_00799",
    "financebench_id_00995",
    "financebench_id_01028",
    "financebench_id_05718",
    "financebench_id_00460",
    "financebench_id_07661",
]

# ── Step 1: Delete old MiniLM dense indexes for the 10 docs ──────────────────

results_all = json.load(open(os.path.join(ROOT, "evaluation", "financebench_results.json")))["results"]
res_map = {r["financebench_id"]: r for r in results_all}

docs_to_rebuild = {}
for tid in TEST_IDS:
    r = res_map[tid]
    docs_to_rebuild[r["doc_name"]] = r

print("=== Step 1: Removing old MiniLM dense indexes ===")
for doc_name in docs_to_rebuild:
    for ext in ("_dense.json", "_dense.faiss"):
        p = os.path.join(RESULTS_DIR, doc_name + ext)
        if os.path.exists(p):
            os.remove(p)
            print(f"  Removed: {doc_name + ext}")

# ── Step 2: Rebuild dense indexes with bge-large ─────────────────────────────

print("\n=== Step 2: Building BGE-large dense indexes (1024-dim) ===")
from pageindexing.dense_index import DenseIndex
import json as _json

for doc_name in docs_to_rebuild:
    tables_path = os.path.join(RESULTS_DIR, doc_name + "_tables.json")
    if not os.path.exists(tables_path):
        print(f"  SKIP {doc_name}: no _tables.json")
        continue

    t0 = time.time()
    tables_data = _json.load(open(tables_path, encoding="utf-8"))
    pages = tables_data.get("pages", [])
    if not pages:
        print(f"  SKIP {doc_name}: no pages in tables JSON")
        continue

    idx = DenseIndex()
    idx.add_pages(pages)
    out_path = os.path.join(RESULTS_DIR, doc_name + "_dense.json")
    idx.save(out_path)
    print(f"  Built {doc_name}: {len(pages)} pages, dim={idx._dim}, {time.time()-t0:.1f}s")

# ── Step 3: Answer the 10 questions ──────────────────────────────────────────

print("\n=== Step 3: Answering 10 questions with BGE-large pipeline ===")
from pageindexing.retriever import Retriever

answers = []
for tid in TEST_IDS:
    r = res_map[tid]
    doc_name = r["doc_name"]
    question = r["question"]

    tree_path = os.path.join(RESULTS_DIR, doc_name + "_structure.json")
    pdf_path = os.path.join(DOCS_DIR, doc_name + ".pdf")
    dense_path = os.path.join(RESULTS_DIR, doc_name + "_dense.json")

    if not os.path.exists(tree_path):
        print(f"  SKIP {tid}: no tree")
        answers.append({"financebench_id": tid, "generated": "[skipped]", "gt": r["ground_truth_answer"]})
        continue

    t0 = time.time()
    retriever = Retriever(tree_path=tree_path, pdf_path=pdf_path, dense_index_path=dense_path)
    result = retriever.query(question)
    generated = result.get("answer", "")
    lat = time.time() - t0

    gt = str(r["ground_truth_answer"])
    answers.append({
        "financebench_id": tid,
        "company": r["company"],
        "question": question[:80],
        "generated": generated[:120],
        "gt": gt[:80],
        "latency": lat,
    })
    print(f"  [{tid}] {r['company']:18s} ({lat:.1f}s)")
    print(f"    Q:  {question[:80]}")
    print(f"    GT: {gt[:80]}")
    print(f"    A:  {generated[:80]}")

# ── Step 4: LLM judge on the 10 answers ──────────────────────────────────────

print("\n=== Step 4: LLM judging 10 answers ===")
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
from llm_accuracy_judge import judge_answer

correct, total = 0, 0
for a in answers:
    if a["generated"] == "[skipped]":
        verdict = "incorrect"
    else:
        j = judge_answer(a["question"], a["gt"], a["generated"])
        verdict = j.get("verdict", "incorrect")
    total += 1
    if verdict == "correct":
        correct += 1
    print(f"  {a['financebench_id']} {a.get('company',''):15s} → {verdict.upper()}")

print(f"\n{'='*50}")
print(f"  BGE-large result: {correct}/{total} = {correct/total*100:.1f}%")
print(f"  MiniLM baseline:  was INCORRECT on all {total} of these (0/{total})")
print(f"{'='*50}")
