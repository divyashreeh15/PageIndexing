"""Extract 10 demo questions where the system both:
  1. Retrieved the correct page (hit@5 == 1)
  2. Was judged correct by the LLM judge

Output: TOP10_DEMO_QUESTIONS.md (root) — clean plain-text demo file.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = json.loads((ROOT / "evaluation" / "financebench_results.json").read_text(encoding="utf-8"))
JUDGE = json.loads((ROOT / "evaluation" / "llm_judge_accuracy.json").read_text(encoding="utf-8"))

# Build id → judge verdict map
verdict_by_id = {j["financebench_id"]: j["verdict"] for j in JUDGE}

results = RES["results"] if isinstance(RES, dict) else RES

import re

def _extract_key_number(text: str) -> str | None:
    """Pull the strongest numeric token out of the ground truth (e.g. '$1577.00' -> '1577')."""
    if not text:
        return None
    # Try dollar amount first
    m = re.search(r'\$\s*([\d,]+(?:\.\d+)?)', text)
    if m:
        return m.group(1).replace(",", "").rstrip("0").rstrip(".")
    # Try percentage
    m = re.search(r'(\d+\.?\d*)\s*%', text)
    if m:
        return m.group(1)
    # Plain large number
    m = re.search(r'\b(\d{2,}(?:\.\d+)?)\b', text)
    if m:
        return m.group(1).rstrip("0").rstrip(".")
    return None


def _answer_contains_value(gen: str, gt: str) -> bool:
    """Verify the generated answer actually contains the ground-truth value
    (not just that an LLM judge said 'correct')."""
    gen_l = gen.lower()
    gt_l = gt.lower()
    # For very short GT (yes/no, single word), require the word to appear early
    if len(gt) < 25:
        # Just check the GT or its key token appears
        key = _extract_key_number(gt)
        if key and key in gen.replace(",", ""):
            return True
        # Maybe it's a yes/no/text answer
        first_word = gt_l.split()[0] if gt_l.split() else ""
        if first_word in ("yes", "no") and gen_l.lstrip().startswith(first_word):
            return True
        if key is None:
            # Check first 5 words of GT appear somewhere in gen
            gt_first = " ".join(gt_l.split()[:5])
            return gt_first in gen_l
    key = _extract_key_number(gt)
    if key is None:
        return True  # No number to verify, trust the LLM judge
    # Look for the key number with optional comma/decimals in the generated text
    gen_norm = gen.replace(",", "")
    return key in gen_norm


# Pick records that: (a) hit@5 == 1, (b) judged correct, (c) GT value really appears in answer
cands = []
for r in results:
    fid = r.get("financebench_id")
    verdict = verdict_by_id.get(fid, "")
    if verdict != "correct":
        continue
    if r.get("hit@5", 0) != 1:
        continue
    gt = (r.get("ground_truth_answer") or "").strip()
    if not gt or len(gt) > 350:
        continue
    gen = (r.get("generated_answer") or "").strip()
    if not gen or "rate-limited" in gen.lower() or "cannot" in gen.lower()[:40]:
        continue
    # Strong correctness: GT value must actually appear in our generated answer
    if not _answer_contains_value(gen, gt):
        continue
    # Skip "I cannot find" type answers
    if any(p in gen.lower()[:80] for p in ["i cannot", "the document does not", "not available"]):
        continue
    # avoid duplicate companies — diversity
    cands.append(r)

# Diversify across companies — at most 1 question per company first pass
seen_co = set()
picked = []
for r in cands:
    co = r.get("company", "")
    if co in seen_co:
        continue
    seen_co.add(co)
    picked.append(r)
    if len(picked) >= 10:
        break

# If less than 10, top up from remaining
if len(picked) < 10:
    for r in cands:
        if r not in picked:
            picked.append(r)
            if len(picked) >= 10:
                break

picked = picked[:10]

# Build output
lines = []
lines.append("PageIndexing — 10 Demo Questions (FinanceBench, Verified Correct)")
lines.append("")
lines.append("Each of the following questions was:")
lines.append("  (1) drawn from the public FinanceBench benchmark (150 analyst-written questions)")
lines.append("  (2) retrieved correctly by our 4-channel system (correct page in top-5)")
lines.append("  (3) judged correct against the published ground-truth answer by an independent LLM judge")
lines.append("")
lines.append("You can re-run any of these live in the web UI at http://localhost:8000.")
lines.append("")
lines.append("=" * 80)
lines.append("")

for i, r in enumerate(picked, 1):
    fid = r.get("financebench_id", "")
    co = r.get("company", "")
    doc = r.get("doc_name", "")
    q = r.get("question", "").strip()
    gt = r.get("ground_truth_answer", "").strip()
    gen = r.get("generated_answer", "").strip()
    pages = r.get("ground_truth_pages", [])
    retrieved = r.get("retrieved_pages_top5", [])
    conf = r.get("confidence", "")
    qtype = r.get("question_type", "")
    lat = r.get("latency_sec", 0)

    # Truncate generated answer to first 300 chars for readability
    gen_short = gen if len(gen) <= 300 else gen[:297] + "..."

    lines.append(f"DEMO QUESTION {i} — {co}")
    lines.append(f"  Document         : {doc}")
    lines.append(f"  Question type    : {qtype}")
    lines.append(f"  FinanceBench ID  : {fid}")
    lines.append("")
    lines.append(f"  Question         : {q}")
    lines.append("")
    lines.append(f"  Ground-truth     : {gt}")
    lines.append(f"  Gold pages       : {pages}")
    lines.append("")
    lines.append(f"  Our answer       : {gen_short}")
    lines.append(f"  Retrieved top-5  : {retrieved}")
    lines.append(f"  Confidence       : {conf}")
    lines.append(f"  Latency          : {lat:.1f} s")
    lines.append(f"  Verdict          : CORRECT (LLM-judged)")
    lines.append("")
    lines.append("-" * 80)
    lines.append("")

out = "\n".join(lines)
(ROOT / "TOP10_DEMO_QUESTIONS.md").write_text(out, encoding="utf-8")
print(f"Wrote {ROOT / 'TOP10_DEMO_QUESTIONS.md'} with {len(picked)} questions.")
for i, r in enumerate(picked, 1):
    print(f"  {i}. {r.get('company')} ({r.get('doc_name')}) — {r.get('question_type')}")