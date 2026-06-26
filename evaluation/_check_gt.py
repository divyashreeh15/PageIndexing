import json

hard_ids = [l.strip() for l in open('evaluation/hard10_ids.txt') if l.strip()]
qs = [json.loads(l) for l in open('evaluation/financebench_open_source.jsonl')]

for q in qs:
    qid = q.get('question_id', q.get('id', ''))
    if qid in hard_ids and '3M' in q.get('question', '') and 'margin' in q.get('question', '').lower():
        print(f"ID: {qid}")
        print(f"Q: {q['question']}")
        print(f"Doc: {q.get('doc_name', q.get('document', ''))}")
        ev = q.get('evidence', [])
        if isinstance(ev, list):
            for e in ev:
                print(f"  Evidence: page={e.get('evidence_page_num')}")
                print(f"  Text: {str(e.get('evidence_text',''))[:200]}")
        else:
            print(f"  Evidence: {ev}")
        print(f"Answer: {str(q.get('answer',''))[:200]}")
        print()
