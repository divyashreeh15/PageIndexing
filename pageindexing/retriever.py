"""
Reasoning-based retriever — ZERO vector embeddings.

Three retrieval channels fused together:
1. Structure Navigation: LLM reasons over the document tree to find relevant sections
2. BM25 Keyword Search: Exact-match for financial terms, dollar amounts, dates  
3. Table Lookup: Finds tables by header/content keyword matching

Numbers stay raw. Tables stay structured. Nothing gets embedded.
"""

import json
import logging
from collections import defaultdict

from .llm import llm_completion
from .utils import extract_json, remove_fields, create_node_mapping
from .table_extractor import search_tables
from .bm25_index import BM25Index

logger = logging.getLogger(__name__)


def query_document(
    question: str,
    tree_structure: list,
    extraction_result: dict,
    bm25_index: BM25Index,
    model: str,
    top_k_bm25: int = 10,
) -> dict:
    """
    Vectorless RAG retrieval pipeline.

    1. BM25 finds pages with exact keyword matches (numbers, terms)
    2. LLM navigates tree structure to find relevant sections
    3. Table search finds tables with matching headers/content
    4. Results are fused with adaptive weighting and sent to LLM

    All numbers reach the LLM as raw text from the PDF — never embedded.
    All tables reach the LLM as structured markdown — never flattened.
    """

    # ── Channel 1: BM25 keyword search ──────────────────────────────────
    print("  [1/4] BM25 keyword search...")
    bm25_results = bm25_index.search(question, top_k=top_k_bm25)
    bm25_pages = [r["page_num"] for r in bm25_results]
    bm25_scores = {r["page_num"]: r["score"] for r in bm25_results}
    if bm25_pages:
        print(f"        Found pages: {bm25_pages[:5]} (scores: {[round(bm25_scores[p], 2) for p in bm25_pages[:5]]})")

    # ── Channel 2: Structure navigation (LLM reasoning) ────────────────
    print("  [2/4] LLM structural reasoning...")
    clean_structure = remove_fields(tree_structure, fields=['text'])
    structure_str = json.dumps(clean_structure, indent=1, ensure_ascii=False)
    # Truncate if too long for context
    if len(structure_str) > 6000:
        structure_str = structure_str[:6000] + "\n... (truncated)"

    navigate_prompt = f"""Given a question and document structure, identify relevant sections.
Return ONLY a JSON object, no other text.

Question: {question}

Document structure:
{structure_str}

Return ONLY this JSON (no explanation before or after):
{{"reasoning": "<brief reasoning>", "relevant_node_ids": ["0001", "0002"], "relevant_pages": "5-12,15-18"}}"""

    nav_response = llm_completion(model=model, prompt=navigate_prompt, max_tokens=800)
    navigation = extract_json(nav_response)

    # Handle various LLM response formats
    if isinstance(navigation, list):
        navigation = navigation[0] if navigation else {}
    if not isinstance(navigation, dict):
        navigation = {}

    reasoning = navigation.get('reasoning', '')
    nav_pages_str = navigation.get('relevant_pages', '')
    nav_node_ids = navigation.get('relevant_node_ids', [])

    nav_pages = []
    if nav_pages_str:
        try:
            nav_pages = _parse_pages(nav_pages_str)
        except ValueError:
            nav_pages = _pages_from_nodes(tree_structure, nav_node_ids)
    elif nav_node_ids:
        nav_pages = _pages_from_nodes(tree_structure, nav_node_ids)

    print(f"        Reasoning: {reasoning[:120]}...")
    print(f"        Identified pages: {nav_pages[:10]}")

    # ── Channel 3: Table search ─────────────────────────────────────────
    print("  [3/4] Table keyword search...")
    table_registry = extraction_result.get("table_registry", [])
    matched_tables = search_tables(table_registry, question)
    table_pages = list(set(t["page_num"] for t in matched_tables[:5]))
    if matched_tables:
        print(f"        Found {len(matched_tables)} matching tables on pages: {table_pages}")

    # ── Fusion: merge all pages with adaptive scoring ───────────────────
    print("  [4/4] Fusing results & generating answer...")
    page_scores = defaultdict(float)

    # Determine query type for adaptive weighting
    is_numeric_query = _is_numeric_query(question)
    is_table_query = _is_table_query(question)

    # BM25 contribution — highest weight for exact keyword matches
    bm25_weight = 3.0 if is_numeric_query else 2.0
    for page_num, score in bm25_scores.items():
        page_scores[page_num] += score * bm25_weight

    # Structure navigation contribution
    nav_weight = 4.0
    for page_num in nav_pages:
        page_scores[page_num] += nav_weight

    # Double-signal boost: pages found by BOTH BM25 and structure are very likely relevant
    bm25_page_set = set(bm25_pages)
    nav_page_set = set(nav_pages)
    overlap_pages = bm25_page_set & nav_page_set
    for page_num in overlap_pages:
        page_scores[page_num] += 10.0

    # Table match contribution — use table rank to discount lower-quality matches
    for rank, table in enumerate(matched_tables[:8]):
        table_boost = max(12.0 - rank * 1.5, 2.0)  # top table: +12, second: +10.5, etc.
        page_scores[table["page_num"]] += table_boost

    # Financial statement page boost: pages with text-parsed financial tables
    # are the authoritative source for financial figures
    for page in extraction_result.get("pages", []):
        for tbl in page.get("tables", []):
            if tbl.get("source") == "text_parsed":
                page_scores[page["page_num"]] += 15.0 if is_table_query else 10.0

    # Add adjacent pages for context (±1 page for high-scoring pages)
    top_pages = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)[:5]
    for p in top_pages:
        for adj in [p - 1, p + 1]:
            if adj > 0 and adj not in page_scores:
                page_scores[adj] += 1.0  # low score for context pages

    # Sort by combined score, take top pages
    ranked_pages = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)
    selected_pages = ranked_pages[:15]

    # ── Build context for LLM ───────────────────────────────────────────
    context_parts = []

    # Add page content with tables preserved as markdown
    for p in sorted(selected_pages):
        page_content = _get_page_with_tables(extraction_result, p)
        if page_content:
            context_parts.append(f"--- Page {p} ---\n{page_content}")

    # Add explicitly matched tables at the top (high priority)
    table_context = ""
    if matched_tables:
        table_parts = []
        seen_table_ids = set()
        for t in matched_tables[:8]:  # increased from 5 to 8
            tid = t.get('table_id', '')
            if tid in seen_table_ids:
                continue
            seen_table_ids.add(tid)
            table_md = t['markdown']
            # Include footnotes if available
            if t.get('footnotes'):
                fn_text = '\n'.join(f"  {fn['marker']} {fn['text']}" for fn in t['footnotes'])
                table_md += f"\nFootnotes:\n{fn_text}"
            table_parts.append(f"[Table from page {t['page_num']}]\n{table_md}")
        table_context = "\n\n".join(table_parts)

    context = "\n\n".join(context_parts)

    # Smart context truncation — avoid cutting mid-page/mid-table
    max_context_chars = 14000
    if len(context) > max_context_chars:
        context = _smart_truncate(context, max_context_chars)

    # ── Generate answer ─────────────────────────────────────────────────
    answer_prompt = f"""You are a senior financial analyst reviewing an SEC filing. Answer this question using ONLY the document context below.

CRITICAL RULES:
- Use EXACT figures from the document. Do not round or estimate.
- If a table says "(in millions)" or "[scale: millions]", multiply cell values by 1,000,000 when stating totals.
- Parenthetical values like (1,234) mean NEGATIVE 1,234.
- Em dashes (—) in tables mean zero or not applicable.
- Cite specific page numbers for every claim.
- If the answer involves comparing years, state both figures explicitly.
- If you cannot find the exact answer, say so rather than guessing.
- IMPORTANT: Match the EXACT line item asked about. "Revenue" is NOT "capital expenditures". 
  "Net income" is NOT "operating income". Read row labels carefully.
- For capital expenditures/capex, look in the Cash Flow Statement or segment data, NOT in income statements.
- For revenue/sales, look in the Income Statement or selected financial data.
- For assets/liabilities, look in the Balance Sheet.

Question: {question}

{f"Relevant tables:{chr(10)}{table_context}{chr(10)}{chr(10)}" if table_context else ""}Document context (pages {', '.join(str(p) for p in sorted(selected_pages))}):
{context}

Return JSON:
{{
    "answer": "<detailed answer with exact figures and page citations>",
    "confidence": "high" or "medium" or "low",
    "source_pages": [<page numbers used>],
    "key_figures": ["$X.XB revenue", "XX% growth", etc.]
}}"""

    answer_response = llm_completion(model=model, prompt=answer_prompt, max_tokens=2000)

    if not answer_response:
        # LLM returned empty (likely rate-limited) — return raw context as fallback
        fallback_answer = "LLM was rate-limited and could not generate an answer. "
        fallback_answer += f"However, relevant content was found on pages: {sorted(selected_pages)[:10]}. "
        if matched_tables:
            fallback_answer += f"Matched {len(matched_tables)} tables. "
            top_table = matched_tables[0]
            fallback_answer += f"Top table from page {top_table['page_num']}:\n\n{top_table['markdown']}"
        return {
            'question': question,
            'answer': fallback_answer,
            'confidence': 'low',
            'reasoning': reasoning,
            'source_pages': sorted(selected_pages),
            'key_figures': [],
            'retrieval_details': {
                'bm25_pages': bm25_pages[:5],
                'structure_pages': nav_pages[:5],
                'table_pages': table_pages[:5],
                'fused_pages': sorted(selected_pages),
            }
        }

    result = extract_json(answer_response)

    if isinstance(result, list):
        result = result[0] if result else {}
    if not isinstance(result, dict):
        result = {'answer': str(result) if result else 'Unable to parse answer.'}

    return {
        'question': question,
        'answer': result.get('answer', 'Unable to generate answer from available context.'),
        'confidence': result.get('confidence', 'unknown'),
        'reasoning': reasoning,
        'source_pages': result.get('source_pages', sorted(selected_pages)),
        'key_figures': result.get('key_figures', []),
        'retrieval_details': {
            'bm25_pages': bm25_pages[:5],
            'structure_pages': nav_pages[:5],
            'table_pages': table_pages[:5],
            'fused_pages': sorted(selected_pages),
        }
    }


def _is_numeric_query(question: str) -> bool:
    """Detect if a query is asking for specific numbers/figures."""
    numeric_indicators = [
        'how much', 'what was', 'what were', 'total', 'amount',
        'revenue', 'income', 'profit', 'loss', 'cost', 'expense',
        'price', 'rate', 'ratio', 'margin', 'growth', 'decline',
        'increase', 'decrease', 'percentage', 'number of', 'how many',
        'capex', 'ebitda', 'eps', 'dividend', 'debt', 'asset',
    ]
    q_lower = question.lower()
    return any(ind in q_lower for ind in numeric_indicators)


def _is_table_query(question: str) -> bool:
    """Detect if a query is likely answered by table data."""
    table_indicators = [
        'revenue', 'income', 'balance sheet', 'cash flow', 'profit',
        'loss', 'assets', 'liabilities', 'equity', 'earnings',
        'operating', 'financial', 'consolidated', 'segment',
        'quarterly', 'annual', 'fiscal', 'year ended',
        'capex', 'capital expenditure', 'depreciation', 'amortization',
        'debt', 'borrowing', 'dividend', 'share', 'stock',
    ]
    q_lower = question.lower()
    return any(ind in q_lower for ind in table_indicators)


def _smart_truncate(context: str, max_chars: int) -> str:
    """Truncate context at page boundaries rather than mid-content."""
    if len(context) <= max_chars:
        return context

    # Find the last complete page section before the limit
    truncated = context[:max_chars]
    # Look for the last "--- Page N ---" marker
    last_page_marker = truncated.rfind("\n--- Page ")
    if last_page_marker > max_chars * 0.6:  # don't lose too much
        truncated = truncated[:last_page_marker]

    return truncated + "\n... (remaining pages truncated for context window)"


def _get_page_with_tables(extraction_result: dict, page_num: int) -> str:
    """Get page content with tables rendered as structured markdown."""
    for page in extraction_result.get("pages", []):
        if page["page_num"] == page_num:
            parts = []
            if page.get("text"):
                parts.append(page["text"])
            for table in page.get("tables", []):
                parts.append(f"\n[Table {table['table_id']}]\n{table['markdown']}")
            return "\n".join(parts)
    return ""


def _parse_pages(pages_str: str) -> list[int]:
    """Parse '5-7', '3,8', '12' into sorted list of ints."""
    result = []
    for part in pages_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-', 1)
            start, end = int(start.strip()), int(end.strip())
            if start > end:
                continue
            result.extend(range(start, min(end + 1, start + 30)))
        else:
            try:
                result.append(int(part))
            except ValueError:
                continue
    return sorted(set(result))


def _pages_from_nodes(structure, node_ids: list) -> list[int]:
    """Extract page ranges from node IDs."""
    mapping = create_node_mapping(structure if isinstance(structure, list) else [structure])
    pages = set()
    for nid in node_ids:
        node = mapping.get(nid)
        if node:
            start = node.get('start_index', 0)
            end = node.get('end_index', start)
            for p in range(start, min(end + 1, start + 30)):
                pages.add(p)
    return sorted(pages)


# ── Interactive session ─────────────────────────────────────────────────────

def interactive_query(
    tree_path: str,
    pdf_path: str,
    model: str,
):
    """Run an interactive Q&A session over a document."""
    import os
    from .table_extractor import extract_tables_and_text
    from .bm25_index import build_bm25_index

    if not os.path.isfile(tree_path):
        print(f"Error: Tree file not found: {tree_path}")
        return
    if not os.path.isfile(pdf_path):
        print(f"Error: PDF not found: {pdf_path}")
        return

    # Load tree structure
    with open(tree_path, 'r', encoding='utf-8') as f:
        doc_data = json.load(f)
    structure = doc_data.get('structure', doc_data)

    # Build extraction + BM25 index
    print("Extracting tables and text from PDF...")
    extraction_result = extract_tables_and_text(pdf_path)
    print("Building BM25 keyword index...")
    bm25 = build_bm25_index(extraction_result)

    print(f"\nDocument: {doc_data.get('doc_name', 'Unknown')}")
    if doc_data.get('doc_description'):
        print(f"Description: {doc_data['doc_description']}")
    print(f"Pages: {len(extraction_result['pages'])}")
    print(f"Tables found: {len(extraction_result['table_registry'])}")
    print(f"BM25 unique terms: {len(bm25.df)}")
    print("\nAsk questions about the document (type 'quit' to exit):\n")

    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ('quit', 'exit', 'q'):
            break
        if not question:
            continue

        print()
        result = query_document(
            question=question,
            tree_structure=structure,
            extraction_result=extraction_result,
            bm25_index=bm25,
            model=model,
        )

        print(f"\nA: {result['answer']}")
        print(f"\nConfidence: {result['confidence']}")
        print(f"Source pages: {result['source_pages']}")
        if result['key_figures']:
            print(f"Key figures: {', '.join(str(f) for f in result['key_figures'])}")
        print(f"Retrieval: BM25→{result['retrieval_details']['bm25_pages']}, "
              f"Structure→{result['retrieval_details']['structure_pages']}, "
              f"Tables→{result['retrieval_details']['table_pages']}")
        print()
"""
Reasoning-based document retriever.
Uses LLM reasoning over the tree index to find relevant sections -- no vector DB.
Mimics how a human expert navigates documents: read the table of contents,
reason about which sections are relevant, then drill down.
"""

import json
import logging
import PyPDF2

from .llm import llm_completion
from .utils import extract_json, remove_fields, create_node_mapping

logger = logging.getLogger(__name__)


def get_document_info(documents: dict, doc_id: str) -> str:
    """Get metadata about a loaded document."""
    doc = documents.get(doc_id)
    if not doc:
        return json.dumps({'error': f'Document {doc_id} not found'})
    return json.dumps({
        'doc_id': doc_id,
        'doc_name': doc.get('doc_name', ''),
        'doc_description': doc.get('doc_description', ''),
        'page_count': doc.get('page_count', 0),
    })


def get_document_structure(documents: dict, doc_id: str) -> str:
    """Get the tree structure (without text) for a document."""
    doc = documents.get(doc_id)
    if not doc:
        return json.dumps({'error': f'Document {doc_id} not found'})
    structure = doc.get('structure', [])
    clean = remove_fields(structure, fields=['text'])
    return json.dumps(clean, ensure_ascii=False)


def get_page_content(documents: dict, doc_id: str, pages: str) -> str:
    """Retrieve page content by page numbers (e.g., '5-7', '3,8', '12')."""
    doc = documents.get(doc_id)
    if not doc:
        return json.dumps({'error': f'Document {doc_id} not found'})

    try:
        page_nums = _parse_pages(pages)
    except ValueError as e:
        return json.dumps({'error': f'Invalid pages format: {e}'})

    pdf_path = doc.get('path', '')
    page_list = doc.get('pages')

    if page_list:
        results = []
        for p in page_nums:
            if 0 < p <= len(page_list):
                results.append({'page': p, 'content': page_list[p - 1][0]})
        return json.dumps(results, ensure_ascii=False)

    # Fall back to reading PDF directly
    try:
        reader = PyPDF2.PdfReader(pdf_path)
        results = []
        for p in page_nums:
            if 0 < p <= len(reader.pages):
                text = reader.pages[p - 1].extract_text() or ''
                results.append({'page': p, 'content': text})
        return json.dumps(results, ensure_ascii=False)
    except Exception as e:
        return json.dumps({'error': f'Failed to read pages: {e}'})


def _parse_pages(pages_str: str) -> list[int]:
    """Parse '5-7', '3,8', '12' into sorted list of ints."""
    result = []
    for part in pages_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-', 1)
            start, end = int(start.strip()), int(end.strip())
            if start > end:
                raise ValueError(f"Invalid range: {part}")
            result.extend(range(start, end + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


# ── Interactive Query Session ─────────────────────────────────────────────────

def interactive_query(tree_path: str, pdf_path: str, model: str):
    """Run an interactive Q&A session over a document."""
    import os
    from .table_extractor import extract_tables_and_text
    from .bm25_index import build_bm25_index

    if not os.path.isfile(tree_path):
        print(f"Error: Tree structure file not found: {tree_path}")
        return
    if not os.path.isfile(pdf_path):
        print(f"Error: PDF file not found: {pdf_path}")
        return

    with open(tree_path, 'r', encoding='utf-8') as f:
        doc_data = json.load(f)

    structure = doc_data.get('structure', doc_data)

    print(f"\nLoaded document: {doc_data.get('doc_name', 'Unknown')}")
    print("Building search indexes...")
    extraction = extract_tables_and_text(pdf_path)
    bm25 = build_bm25_index(extraction)
    print(f"  Tables: {len(extraction['table_registry'])}, BM25 terms: {len(bm25.df)}")
    print("\nAsk questions about the document (type 'quit' to exit):\n")

    while True:
        question = input("Q: ").strip()
        if question.lower() in ('quit', 'exit', 'q'):
            break
        if not question:
            continue

        print("\nSearching...")
        result = query_document(question, structure, extraction, bm25, model)

        print(f"\nA: {result['answer']}")
        print(f"\nConfidence: {result['confidence']}")
        print(f"Source pages: {result['source_pages']}")
        if result['key_figures']:
            print(f"Key figures: {', '.join(str(f) for f in result['key_figures'])}")
        print()
