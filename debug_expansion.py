"""Quick debug: check what LLM returns for query expansion."""
import sys
sys.path.insert(0, '.')
from pageindexing.llm import llm_completion
from pageindexing.utils import extract_json

question = "What drove revenue change as of the FY22 for AMD?"

prompt = f"""You are helping a BM25 search engine find relevant pages in SEC 10-K/10-Q filings.

Given this analyst question, generate 3 short alternative search queries that use the vocabulary 
commonly found in SEC filings. Focus on how the filing would DESCRIBE the answer (not how an analyst asks).

Rules:
- Each query should be 5-15 words
- Use SEC filing language: "primarily due to", "attributable to", "as a result of", "consisted of"
- Include specific financial terms that would appear on the target page
- If asking about a metric, include both the metric name and common line-item names

Question: {question}

Return ONLY a raw JSON array of 3 strings. No markdown, no code fences, no explanation.
Example: ["revenue increased primarily due to higher volume", "net revenue growth driven by segment performance", "change in net sales attributable to organic growth"]"""

resp = llm_completion(model='gemini/gemini-2.5-flash', prompt=prompt, max_tokens=1000)
print("Raw response:")
print(repr(resp))
print("\nParsed:")
parsed = extract_json(resp)
print(parsed)
print(f"\nIs list: {isinstance(parsed, list)}")
