"""
Page-level summary index for enhanced structure tree traversal.

Two modes:
1. EXTRACTIVE (zero cost): Pull the most informative sentence from each page
   using keyword density scoring. No LLM calls needed.
2. LLM-generated (optional): Use an LLM to summarize pages in batches.

At query time, summaries are injected into the tree outline so the LLM
can see what each page actually contains before deciding which to retrieve.

Storage: {doc_name}_summaries.json in the results directory.
"""

import json
import logging
import os
import re
from collections import Counter

from .llm import llm_completion

logger = logging.getLogger(__name__)


# ── Extractive Summaries (Zero Cost) ─────────────────────────────────────────

# Financial keywords that indicate informative sentences
_FINANCIAL_KEYWORDS = {
    'revenue', 'income', 'margin', 'growth', 'decline', 'increased', 'decreased',
    'segment', 'operating', 'net', 'sales', 'earnings', 'loss', 'profit',
    'cash', 'debt', 'dividend', 'restructuring', 'impairment', 'goodwill',
    'acquisition', 'cost', 'expense', 'capital', 'assets', 'liabilities',
    'billion', 'million', 'percent', 'basis points', 'year-over-year',
    'compared', 'prior year', 'fiscal', 'quarter', 'annual',
}


def _score_sentence(sentence: str) -> float:
    """Score a sentence by financial keyword density + number presence."""
    words = sentence.lower().split()
    if len(words) < 5 or len(words) > 50:
        return 0.0

    score = 0.0
    # Keyword hits
    for w in words:
        if w in _FINANCIAL_KEYWORDS:
            score += 1.0

    # Numbers (dollar amounts, percentages) are highly informative
    numbers = re.findall(r'\$[\d,.]+|\d+\.?\d*%|\d{1,3}(?:,\d{3})+', sentence)
    score += len(numbers) * 2.0

    # Normalize by length (prefer concise informative sentences)
    score = score / (len(words) ** 0.5)

    # Penalize boilerplate
    boilerplate = ['see note', 'refer to', 'the following table', 'as discussed',
                   'incorporated by reference', 'form 10-k', 'item ']
    for bp in boilerplate:
        if bp in sentence.lower():
            score *= 0.3

    return score


def extract_page_summary(page_text: str, max_chars: int = 120, tables: list = None) -> str:
    """
    Extract the single most informative sentence from a page.
    Zero LLM cost — uses keyword density scoring.
    For table-heavy pages, uses table headers as summary.
    """
    if not page_text or len(page_text.strip()) < 20:
        return ""

    # For table-heavy pages, extract topic from table structure
    if tables:
        table_summary = _summarize_tables(tables, max_chars)
        if table_summary:
            return table_summary

    # Split into sentences (rough but effective for financial docs)
    sentences = re.split(r'[.!?]\s+|\n{2,}|\n-\s+', page_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        # Fallback: use first meaningful words as topic hint
        clean = ' '.join(page_text.split()[:20])
        if len(clean) > max_chars:
            clean = clean[:max_chars].rsplit(' ', 1)[0]
        return clean if len(clean) > 15 else ""

    # Score each sentence
    scored = [(s, _score_sentence(s)) for s in sentences]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return the best sentence, truncated
    best = scored[0][0] if scored[0][1] > 0.5 else ""
    if not best:
        # Fallback: take first sentence with any financial keyword
        for s, score in scored:
            if score > 0:
                best = s
                break
        if not best:
            best = sentences[0]  # Last resort: first sentence

    if best and len(best) > max_chars:
        best = best[:max_chars].rsplit(' ', 1)[0] + "..."
    return best


def _summarize_tables(tables: list, max_chars: int = 120) -> str:
    """Extract a brief topic hint from tables on a page."""
    topics = []
    for t in tables[:3]:
        md = t.get("markdown", "")
        if not md:
            continue
        # Take first non-empty line as table header/topic
        for line in md.split("\n"):
            line = line.strip().strip("|").strip()
            if line and len(line) > 10 and not line.startswith("---"):
                topics.append(line[:60])
                break

    if not topics:
        return ""
    result = " | ".join(topics)
    if len(result) > max_chars:
        result = result[:max_chars].rsplit(' ', 1)[0] + "..."
    return result


def generate_extractive_summaries(extraction_result: dict) -> dict[int, str]:
    """
    Generate extractive summaries for all pages — ZERO LLM cost.

    Pulls the most informative sentence from each page based on
    financial keyword density and number presence.

    Returns: dict mapping page_num to summary string.
    """
    pages = extraction_result.get("pages", [])
    if not pages:
        return {}

    summaries: dict[int, str] = {}
    for page in pages:
        page_num = page.get("page_num", 0)
        text = page.get("text", "")
        tables = page.get("tables", [])
        summary = extract_page_summary(text, tables=tables)
        if summary:
            summaries[page_num] = summary

    return summaries


def generate_page_summaries(
    extraction_result: dict,
    model: str = "gemini/gemini-2.5-flash",
    batch_size: int = 10,
) -> dict[int, str]:
    """
    Generate 1-line summaries for each page in a document.

    Processes pages in batches to minimize LLM calls.
    Each summary is ~10-20 words capturing the key content of that page.

    Args:
        extraction_result: The tables/extraction JSON with 'pages' list.
        model: LLM to use for summarization.
        batch_size: Number of pages per LLM call.

    Returns:
        dict mapping page_num (1-indexed) to summary string.
    """
    pages = extraction_result.get("pages", [])
    if not pages:
        return {}

    summaries: dict[int, str] = {}
    total_pages = len(pages)

    print(f"  Generating page summaries ({total_pages} pages, batch={batch_size})...")

    for i in range(0, total_pages, batch_size):
        batch = pages[i:i + batch_size]
        batch_summaries = _summarize_batch(batch, model)
        summaries.update(batch_summaries)

        if (i + batch_size) % 50 == 0 or i + batch_size >= total_pages:
            done = min(i + batch_size, total_pages)
            print(f"    {done}/{total_pages} pages summarized")

    return summaries


def _summarize_batch(pages: list[dict], model: str) -> dict[int, str]:
    """Summarize a batch of pages in a single LLM call."""
    # Build the page content block
    page_texts = []
    for page in pages:
        page_num = page.get("page_num", 0)
        text = page.get("text", "")[:1500]  # First 1500 chars captures key content
        tables = page.get("tables", [])
        table_hint = ""
        if tables:
            # Include table headers as hints
            headers = []
            for t in tables[:3]:
                md = t.get("markdown", "")
                first_line = md.split("\n")[0] if md else ""
                if first_line:
                    headers.append(first_line[:80])
            if headers:
                table_hint = f" [Tables: {'; '.join(headers)}]"

        page_texts.append(f"--- PAGE {page_num} ---\n{text}{table_hint}")

    combined = "\n\n".join(page_texts)

    prompt = f"""Summarize each page of this SEC financial filing in exactly ONE line (10-20 words).
Focus on: what financial data, metrics, or topics appear on that page.
Include specific numbers, company names, or section topics when visible.

{combined}

Return one line per page in this exact format (no other text):
PAGE_NUMBER|summary text here

Example:
1|Cover page, filing date Dec 2022, registrant 3M Company
2|Table of contents for 10-K annual report"""

    response = llm_completion(model=model, prompt=prompt, max_tokens=4000)
    if not response:
        return {}

    # Parse line-based format: "PAGE_NUMBER|summary"
    import re
    results = {}
    for line in response.strip().split("\n"):
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 1)
        try:
            # Extract page number (handle "PAGE 5" or just "5")
            page_str = re.sub(r'[^0-9]', '', parts[0])
            if page_str:
                page_num = int(page_str)
                summary = parts[1].strip()
                if summary:
                    results[page_num] = summary
        except (ValueError, IndexError):
            continue

    return results


def save_summaries(summaries: dict[int, str], path: str):
    """Save page summaries to JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"page_summaries": summaries}, f, indent=2)
    print(f"  Saved {len(summaries)} page summaries to {os.path.basename(path)}")


def load_summaries(path: str) -> dict[int, str]:
    """Load page summaries from JSON file. Returns empty dict if not found."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("page_summaries", {})
        return {int(k): v for k, v in raw.items()}
    except (json.JSONDecodeError, ValueError):
        return {}


def format_tree_with_summaries(tree_structure: list, summaries: dict[int, str]) -> str:
    """
    Format the tree outline with page summaries injected under leaf nodes.

    Only adds summaries for leaf nodes to help the LLM pick specific pages.
    For large sections (>8 pages), shows a sampled subset to keep prompt manageable.
    """
    from .retriever import _flatten_tree

    lines = []
    for node, depth in _flatten_tree(tree_structure):
        indent = "  " * depth
        title = node.get("title", "Untitled")
        start = node.get("start_index", 0)
        end = node.get("end_index", start)
        node_id = node.get("node_id", "")
        lines.append(f"{indent}- [{node_id}] {title} (pages {start}–{end})")

        # Add page summaries for leaf nodes (no children)
        has_children = bool(node.get("nodes"))
        page_span = end - start + 1

        if not has_children and summaries:
            if page_span <= 10:
                # Small sections: show all pages
                for p in range(start, end + 1):
                    if p in summaries:
                        lines.append(f"{indent}    p{p}: {summaries[p]}")
            elif page_span <= 30:
                # Medium sections (like MD&A): show every page that has a summary
                # but cap at ~15 lines to keep prompt reasonable
                shown = 0
                for p in range(start, end + 1):
                    if p in summaries and shown < 15:
                        lines.append(f"{indent}    p{p}: {summaries[p]}")
                        shown += 1
            # Large sections (>30 pages): skip summaries, too broad

    return "\n".join(lines)
