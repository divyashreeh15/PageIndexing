import json

d = json.load(open('evaluation/financebench_results.json'))
batch0_ids = [
    'financebench_id_03029','financebench_id_00499','financebench_id_01226',
    'financebench_id_01865','financebench_id_00807','financebench_id_01858',
    'financebench_id_02987','financebench_id_07966','financebench_id_04735',
    'financebench_id_03856'
]
for i, fid in enumerate(batch0_ids, 1):
    r = next(x for x in d['results'] if x['financebench_id'] == fid)
    q = r.get('question', r.get('financebench_id', ''))
    gt = r.get('ground_truth_answer', '')
    ans = r.get('generated_answer', '')
    print(f'Q{i} [{fid}]')
    print(f'  Q:  {q[:120]}')
    print(f'  GT: {gt}')
    print(f'  A:  {ans[:300]}')
    print()
