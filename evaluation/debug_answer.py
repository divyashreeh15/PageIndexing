"""Debug answer parsing issues."""
import sys
sys.path.insert(0, '.')
from pageindexing.llm import llm_completion
from pageindexing.utils import extract_json

prompt = (
    "You are a senior financial analyst. Answer this question.\n"
    "Question: What is 2+2?\n"
    'Return JSON: {"answer": "<answer>", "confidence": "high", "source_pages": [], "key_figures": []}'
)

resp = llm_completion(model='gemini/gemini-2.5-flash', prompt=prompt, max_tokens=200)
print('RAW RESPONSE:', repr(resp))
print()
parsed = extract_json(resp)
print('PARSED:', parsed)
print('TYPE:', type(parsed))
