"""Test _classify_financial_question on the weak questions."""
import sys
sys.path.insert(0, '.')
from pageindexing.retriever import _classify_financial_question

tests = [
    "What are the geographies that American Express primarily operates in as of 2022?",
    "What was the largest liability in American Express's Balance Sheet in 2022?",
    "what is the FY2015 depreciation and amortization (D&A from cash flow statement) % margin for AMD?",
]

for q in tests:
    result = _classify_financial_question(q)
    print(f"Q: {q[:80]}")
    print(f"  → classified as: {result}")
    print()
