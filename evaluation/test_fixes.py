"""Comprehensive tests for the improved extract_json function."""
import sys
sys.path.insert(0, '.')
from pageindexing.utils import extract_json

passed = 0
failed = 0

def test(name, result, check_fn, detail=""):
    global passed, failed
    ok = check_fn(result)
    status = "PASS" if ok else "FAIL"
    if not ok:
        failed += 1
        print(f"  [{status}] {name}: got {type(result).__name__} = {repr(result)[:120]}")
        if detail:
            print(f"         {detail}")
    else:
        passed += 1
        print(f"  [{status}] {name}")

print("=== Fix 1 & 4: extract_json hardening tests ===\n")

# 1. Empty / None inputs → always dict
test("Empty string → dict", extract_json(""), lambda r: isinstance(r, dict) and r == {})
test("None → dict", extract_json(None), lambda r: isinstance(r, dict) and r == {})

# 2. Normal JSON object
test("Normal JSON", extract_json('{"answer": "test", "confidence": "high"}'),
     lambda r: isinstance(r, dict) and r['answer'] == 'test')

# 3. JSON in code fences
test("Code-fenced JSON", extract_json('```json\n{"answer": "fenced"}\n```'),
     lambda r: isinstance(r, dict) and r['answer'] == 'fenced')

# 4. Truncated code fence (no closing ```)
test("Truncated code fence", extract_json('```json\n{"answer": "trunc"}'),
     lambda r: isinstance(r, dict) and r['answer'] == 'trunc')

# 5. JSON array → preserved as list
test("JSON array", extract_json('["a", "b", "c"]'),
     lambda r: isinstance(r, list) and len(r) == 3)

# 6. Scalar returns → MUST be wrapped in dict (the core fix)
test("null → wrapped dict", extract_json("null"),
     lambda r: isinstance(r, dict), "scalar null should be wrapped as dict")
test("integer → wrapped dict", extract_json("42"),
     lambda r: isinstance(r, dict) and r.get('answer') == '42')
test("string → wrapped dict", extract_json('"just a string"'),
     lambda r: isinstance(r, dict))
test("boolean → wrapped dict", extract_json("true"),
     lambda r: isinstance(r, dict))

# 7. Empty list → empty list (caller handles)
test("Empty list", extract_json("[]"), lambda r: isinstance(r, list) and len(r) == 0)

# 8. Thinking + JSON (Gemini-style)
test("Think block + JSON",
     extract_json('<think>Let me analyze...</think>\n\n```json\n{"answer": "thought"}\n```'),
     lambda r: isinstance(r, dict) and r['answer'] == 'thought')

# 9. Fix 4: Nested braces in reasoning text before actual JSON
# The old greedy regex would grab everything from first { to last }
thinking_with_braces = (
    "Let me calculate: {revenue / expenses} = {17606 / 11508} = 1.53. "
    "Now I'll format the answer.\n"
    '{"answer": "The ratio is 1.53", "confidence": "high", "source_pages": [54], "key_figures": ["1.53"]}'
)
r = extract_json(thinking_with_braces)
test("Nested braces in reasoning (Fix 4)",
     r, lambda r: isinstance(r, dict) and 'ratio' in r.get('answer', '').lower(),
     f"Should find the LAST JSON object, not the reasoning braces. Got: {r}")

# 10. Trailing comma cleanup
test("Trailing comma in object",
     extract_json('{"answer": "test", "confidence": "high",}'),
     lambda r: isinstance(r, dict) and r['answer'] == 'test')

# 11. Truncated array (token limit)
test("Truncated array",
     extract_json('["0033", "0010", "0017'),
     lambda r: isinstance(r, list) and len(r) == 2)

# 12. Prose fallback with financial keywords
test("Prose with financial data",
     extract_json("The total revenue was $17,606 million on page 54. Operating income was $6,098 million."),
     lambda r: isinstance(r, dict) and r.get('answer') and '$17,606' in r.get('answer', ''))

# 13. Multiline JSON (newlines in values)
test("Multiline JSON values",
     extract_json('{"answer": "Revenue was\\n$17,606 million", "confidence": "high", "source_pages": [54]}'),
     lambda r: isinstance(r, dict) and r.get('confidence') == 'high')

# 14. JSON with 'None' Python literal
test("Python None literal",
     extract_json('{"answer": "test", "reasoning": None}'),
     lambda r: isinstance(r, dict) and r['answer'] == 'test')

# 15. Deeply nested JSON with answer object
deep_json = '{"answer": "Adobe operating margin declined from 36.8% to 34.6%", "confidence": "medium", "source_pages": [54, 55], "key_figures": ["36.8%", "34.6%"]}'
test("Deep financial answer JSON",
     extract_json(deep_json),
     lambda r: isinstance(r, dict) and '36.8%' in r.get('answer', ''))

# 16. Response with reasoning before JSON (common with Gemini Flash thinking)
gemini_thinking = """I need to find the operating margin for Adobe FY2022.

Looking at the income statement on page 54:
- Revenue: $17,606 million
- Operating income: $6,098 million
- Operating margin: 6,098 / 17,606 = 34.6%

For FY2021:
- Revenue: $15,785 million  
- Operating income: $5,802 million
- Operating margin: 5,802 / 15,785 = 36.8%

{"answer": "Adobe's operating margin declined from 36.8% in FY2021 to 34.6% in FY2022, a decrease of 2.2 percentage points.", "confidence": "high", "source_pages": [54], "key_figures": ["36.8%", "34.6%", "2.2%"]}"""
r = extract_json(gemini_thinking)
test("Gemini thinking + trailing JSON",
     r, lambda r: isinstance(r, dict) and 'declined' in r.get('answer', '').lower(),
     f"Got: {repr(r)[:150]}")

print(f"\n{'='*50}")
print(f"Results: {passed} passed, {failed} failed out of {passed + failed}")
if failed == 0:
    print("All tests passed!")
else:
    print(f"*** {failed} test(s) FAILED ***")
    sys.exit(1)
