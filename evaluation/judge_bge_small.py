"""Re-judge 50Q bge-small results fresh (ignoring cache)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))
from llm_accuracy_judge import judge_answer

os.chdir(os.path.dirname(os.path.abspath(__file__)))

data = json.load(open('financebench_results.json'))
results = data['results']
print(f'Judging {len(results)} results fresh (bge-small run)...')

judgments = []
correct = 0
skipped = 0
for i, r in enumerate(results, 1):
    gen = r.get('generated_answer', '')
    if not gen or gen == '[skipped]':
        v = 'incorrect'
        reason = 'No answer generated'
        skipped += 1
    else:
        j = judge_answer(r['question'], r['ground_truth_answer'], gen)
        v = j['verdict']
        reason = j.get('reason', '')
    if v == 'correct':
        correct += 1
    judgments.append({'financebench_id': r['financebench_id'], 'verdict': v, 'reason': reason})
    status = 'CORRECT' if v == 'correct' else 'wrong'
    print(f'  [{i:02d}/{len(results)}] {r["financebench_id"]} -> {status}')

answered = len(results) - skipped
print(f'\n=== bge-small + improvements (50Q) ===')
print(f'Correct:   {correct}/{len(results)} = {correct/len(results)*100:.1f}%  (of all 50)')
if answered > 0:
    print(f'Correct (answered only): {correct}/{answered} = {correct/answered*100:.1f}%  ({skipped} skipped/failed)')

json.dump(judgments, open('llm_judge_accuracy_bge_small.json', 'w'), indent=2)
print('Saved to llm_judge_accuracy_bge_small.json')
