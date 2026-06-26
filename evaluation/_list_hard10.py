import json

hard_ids = [l.strip() for l in open('evaluation/hard10_ids.txt') if l.strip()]
qs = [json.loads(l) for l in open('evaluation/financebench_open_source.jsonl')]

for q in qs:
    qid = q['financebench_id']
    if qid in hard_ids:
        gt_page = q['evidence'][0]['evidence_page_num'] + 1
        doc = q['doc_name']
        question = q['question'][:120]
        print(f"{qid}: doc={doc}, GT_page={gt_page}")
        print(f"  Q: {question}")
        print()
