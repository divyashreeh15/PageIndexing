"""Test extract_json with edge cases that Gemini might produce."""
import sys
sys.path.insert(0, '.')
from pageindexing.utils import extract_json

# Test cases that could produce "Unable to parse answer."
# The code path is:
#   result = extract_json(answer_response)
#   if isinstance(result, list): result = result[0] if result else {}
#   if not isinstance(result, dict): result = {'answer': str(result) if result else 'Unable to parse answer.'}

# Case 1: Empty response
r1 = extract_json("")
print(f"Empty string: type={type(r1).__name__}, value={r1}, is_dict={isinstance(r1, dict)}")

# Case 2: None
r2 = extract_json(None)
print(f"None: type={type(r2).__name__}, value={r2}, is_dict={isinstance(r2, dict)}")

# Case 3: Just text, no JSON keywords
r3 = extract_json("I cannot determine the answer from the given context.")
print(f"No-match text: type={type(r3).__name__}, value={repr(str(r3)[:100])}, is_dict={isinstance(r3, dict)}")

# Case 4: Gemini thinking block + JSON
r4 = extract_json('<think>Let me analyze...</think>\n\n```json\n{"answer": "test"}\n```')
print(f"Think+JSON: type={type(r4).__name__}, value={r4}, is_dict={isinstance(r4, dict)}")

# Case 5: Very long response with nested braces in thinking
thinking = "Let me calculate the ratio: {revenue / expenses} = {17606 / 11508}"
r5 = extract_json(thinking + '\n{"answer": "test", "confidence": "high"}')
print(f"Nested braces: type={type(r5).__name__}, value={r5}, is_dict={isinstance(r5, dict)}")

# Case 6: JSON string (not object)
r6 = extract_json('"just a string"')
print(f"JSON string: type={type(r6).__name__}, value={repr(r6)[:60]}, is_dict={isinstance(r6, dict)}")

# Case 7: Empty list
r7 = extract_json("[]")
print(f"Empty list: type={type(r7).__name__}, value={r7}")
# After the isinstance(result, list) check: result = result[0] if result else {}
# Empty list -> result = {} -> dict -> gets 'Unable to generate answer...'

# Case 8: Gemini returns null
r8 = extract_json("null")
print(f"Null: type={type(r8).__name__}, value={r8}, is_dict={isinstance(r8, dict)}")

# Case 9: Response is just prose with financial terms (triggers last-resort)
r9 = extract_json("The total revenue was $17,606 million on page 54. The operating income declined.")
print(f"Prose fallback: type={type(r9).__name__}, is_dict={isinstance(r9, dict)}")
if isinstance(r9, dict):
    print(f"  answer: {r9.get('answer', 'MISSING')[:80]}")

# Case 10: Integer result
r10 = extract_json("42")
print(f"Integer: type={type(r10).__name__}, value={r10}, is_dict={isinstance(r10, dict)}")
# This would -> not isinstance(dict) -> str(42) = "42" -> {'answer': '42'} -> works but bad

# Case 11: Response with \n that breaks regex
long_resp = '{"answer": "The revenue was\n$17,606 million", "confidence": "high", "source_pages": [54]}'
r11 = extract_json(long_resp)
print(f"Multiline JSON: type={type(r11).__name__}, is_dict={isinstance(r11, dict)}")
if isinstance(r11, dict):
    print(f"  answer: {r11.get('answer', 'MISSING')[:80]}")
