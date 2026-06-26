"""
Reasoning-based retriever — ZERO vector embeddings.

Three retrieval channels fused together:
1. BM25 Keyword Search: Exact-match for financial terms, dollar amounts, dates
2. Table Lookup: Finds tables by header/content keyword matching
3. Structure Tree Traversal: LLM navigates hierarchical node tree to locate sections

Numbers stay raw. Tables stay structured. Nothing gets embedded.
"""

import json
import logging
from collections import defaultdict

from .llm import llm_completion
from .utils import extract_json
from .table_extractor import search_tables
from .bm25_index import BM25Index

logger = logging.getLogger(__name__)


# ── Cross-Encoder Reranker (local, no API cost) ────────────────────────────

_cross_encoder_model = None

def _get_cross_encoder():
    """Lazy-load the cross-encoder model (first call downloads ~80MB)."""
    global _cross_encoder_model
    if _cross_encoder_model is None:
        from sentence_transformers import CrossEncoder
        _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder_model


def cross_encoder_rerank(question: str, pages: list[int], extraction_result: dict,
                         top_k: int = 5) -> list[int]:
    """
    Cross-encoder reranking of candidate pages (paper §3.3 alignment).

    Scores each (question, page_text) pair jointly with a cross-encoder,
    then returns pages sorted by relevance score. This mirrors the base
    paper's Cohere rerank step but runs locally at zero cost.
    """
    if len(pages) <= top_k:
        return pages

    ce = _get_cross_encoder()

    pairs = []
    valid_pages = []
    for p in pages[:15]:  # cap at 15 candidates
        content = _get_page_with_tables(extraction_result, p)
        if not content:
            continue
        # Truncate to ~512 tokens worth of text for cross-encoder input limit
        snippet = content[:1500]
        pairs.append((question, snippet))
        valid_pages.append(p)

    if not pairs:
        return pages[:top_k]

    scores = ce.predict(pairs)
    scored = sorted(zip(valid_pages, scores), key=lambda x: x[1], reverse=True)
    reranked = [p for p, _ in scored[:top_k]]

    # Append remaining pages not in reranked list
    remaining = [p for p in pages if p not in reranked]
    return reranked + remaining


# ── LLM Reranking (Paper §3.3 — cross-encoder alternative) ─────────────────

def llm_rerank(question: str, pages: list[int], extraction_result: dict,
               model: str, top_k: int = 5) -> list[int]:
    """
    LLM-based reranking of candidate pages.

    Instead of a cross-encoder, we ask the LLM to score which of the
    candidate pages are most relevant to the question. This mimics
    the paper's reranking step (§3.3) but uses a fast model.

    Returns: reranked list of page numbers (most relevant first).
    """
    if len(pages) <= top_k:
        return pages

    # Use the same model passed in for reranking
    rerank_model = model

    # Build concise page summaries for the LLM
    candidates = []
    for p in pages[:15]:  # cap at 15 candidates
        content = _get_page_with_tables(extraction_result, p)
        if not content:
            continue
        # Truncate each page to ~500 chars for the reranking prompt
        snippet = content[:500].replace("\n", " ").strip()
        candidates.append({"page": p, "snippet": snippet})

    if not candidates:
        return pages[:top_k]

    page_list = "\n".join(
        f"  Page {c['page']}: {c['snippet']}..."
        for c in candidates
    )

    prompt = f"""You are a financial document retrieval system. Rank the most relevant pages for this question.

Question: {question}

Candidate pages:
{page_list}

Return ONLY a JSON array of the {top_k} most relevant page numbers, ordered from most to least relevant.
Example: [43, 56, 70, 72, 45]"""

    response = llm_completion(model=rerank_model, prompt=prompt, max_tokens=200)
    if not response:
        return pages[:top_k]

    reranked = extract_json(response)
    if isinstance(reranked, list):
        # Validate: only keep pages that were in candidates
        valid_pages = {c["page"] for c in candidates}
        reranked = [p for p in reranked if isinstance(p, int) and p in valid_pages]
        if reranked:
            # Append any remaining pages not in reranked list
            remaining = [p for p in pages if p not in reranked]
            return reranked + remaining
    return pages[:top_k]


# ── Structure Tree Traversal (Paper §3.2.2) ─────────────────────────────────

def _flatten_tree(nodes, depth=0):
    """Flatten a nested tree into a list of (node, depth) tuples."""
    result = []
    for node in nodes:
        result.append((node, depth))
        if node.get("nodes"):
            result.extend(_flatten_tree(node["nodes"], depth + 1))
    return result


def _format_tree_for_llm(tree_structure):
    """Format the hierarchical node tree as a readable outline for LLM traversal."""
    lines = []
    for node, depth in _flatten_tree(tree_structure):
        indent = "  " * depth
        title = node.get("title", "Untitled")
        start = node.get("start_index", "?")
        end = node.get("end_index", "?")
        node_id = node.get("node_id", "")
        lines.append(f"{indent}- [{node_id}] {title} (pages {start}–{end})")
    return "\n".join(lines)


def structure_tree_retrieve(question: str, tree_structure: list, model: str) -> list[int]:
    """
    Hierarchical node-based reasoning retrieval (paper §3.2.2).

    The LLM traverses the document tree structure to identify which
    sections are relevant, then returns the corresponding page ranges.
    This mimics an analyst reading a 10-K table of contents to find
    the right section before reading.

    Returns: sorted list of page numbers from relevant tree nodes.
    """
    if not tree_structure:
        return []

    tree_outline = _format_tree_for_llm(tree_structure)

    prompt = f"""You are a financial analyst navigating a SEC filing's table of contents.
Given the document structure below, identify which sections contain information to answer the question.

Document structure:
{tree_outline}

Question: {question}

Return a JSON array of the node_ids of the most relevant sections (max 5 sections).
Only select sections that are directly relevant. Prefer specific subsections over broad parent sections.

Return ONLY a JSON array like: ["0004", "0012", "0015"]"""

    response = llm_completion(model=model, prompt=prompt, max_tokens=500)
    if not response:
        return []

    selected_ids = extract_json(response)
    if not isinstance(selected_ids, list):
        return []

    # Map selected node IDs to page ranges
    pages = set()
    all_nodes = _flatten_tree(tree_structure)
    for node, _ in all_nodes:
        nid = node.get("node_id", "")
        if nid in selected_ids:
            start = node.get("start_index", 0)
            end = node.get("end_index", start)
            for p in range(start, end + 1):
                pages.add(p)

    return sorted(pages)


def query_document(
    question: str,
    tree_structure: list,
    extraction_result: dict,
    bm25_index: BM25Index,
    model: str,
    top_k_bm25: int = 10,
    knowledge_graph=None,
    multimodal_data: dict = None,
    use_cross_encoder: bool = True,
    fusion_weights: dict = None,
    skip_answer: bool = False,
    dense_index=None,
    page_summaries: dict = None,
) -> dict:
    """
    Vectorless RAG retrieval pipeline — 3 channels + 1 LLM call.

    1. BM25 finds pages with exact keyword matches (numbers, terms)
    2. Table search finds tables with matching headers/content
    3. Structure tree traversal: LLM navigates document hierarchy (paper §3.2.2)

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

    # ── Channel 2: Table search ─────────────────────────────────────────
    print("  [2/4] Table keyword search...")
    table_registry = extraction_result.get("table_registry", [])
    matched_tables = search_tables(table_registry, question)
    table_pages = list(set(t["page_num"] for t in matched_tables[:5]))
    if matched_tables:
        print(f"        Found {len(matched_tables)} matching tables on pages: {table_pages}")

    # ── Channel 3: Structure tree traversal (paper §3.2.2) ──────────────
    print("  [3/4] Structure tree traversal...")
    structure_pages = []
    if tree_structure:
        structure_pages = structure_tree_retrieve(question, tree_structure, model)
        if structure_pages:
            print(f"        LLM selected pages: {structure_pages[:10]}")
        else:
            print(f"        No relevant sections found via tree traversal")

    # ── Fusion: merge all pages with adaptive scoring ───────────────────
    print("  [4/4] Fusing results & generating answer...")
    page_scores = defaultdict(float)

    # Determine query type for adaptive weighting
    is_numeric_query = _is_numeric_query(question)
    is_table_query = _is_table_query(question)

    # Configurable fusion weights (original hand-tuned, best on days 1-4)
    fw = fusion_weights or {}
    w_bm25 = fw.get('bm25', 2.0)
    w_bm25_rank1 = fw.get('bm25_rank1', 25.0)
    w_bm25_confidence = fw.get('bm25_confidence', 15.0)
    w_table_base = fw.get('table', 15.0)
    w_overlap_bm25_table = fw.get('overlap_bm25_table', 15.0)
    w_structure_base = fw.get('structure', 8.0)
    w_overlap_bm25_struct = fw.get('overlap_bm25_struct', 8.0)
    w_triple_overlap = fw.get('triple_overlap', 5.0)
    w_text_parsed_table = fw.get('text_parsed_table', 15.0)

    # BM25 contribution — highest weight for exact keyword matches
    for page_num, score in bm25_scores.items():
        page_scores[page_num] += score * w_bm25

    # BM25 rank-1 boost: the top BM25 result is often the exact answer page
    if bm25_pages:
        page_scores[bm25_pages[0]] += w_bm25_rank1
        if len(bm25_pages) >= 2:
            # Confidence boost: large score gap means BM25 is very confident
            top_score = bm25_scores.get(bm25_pages[0], 0)
            second_score = bm25_scores.get(bm25_pages[1], 0)
            if second_score > 0 and (top_score / second_score) > 1.15:
                page_scores[bm25_pages[0]] += w_bm25_confidence

    # Table match contribution — use table rank to discount lower-quality matches
    for rank, table in enumerate(matched_tables[:8]):
        table_boost = max(w_table_base - rank * 1.5, 2.0)
        page_scores[table["page_num"]] += table_boost

    # BM25 + Table overlap boost
    bm25_page_set = set(bm25_pages)
    table_page_set = set(table_pages)
    structure_page_set = set(structure_pages)
    overlap_pages = bm25_page_set & table_page_set
    for page_num in overlap_pages:
        page_scores[page_num] += w_overlap_bm25_table

    # Structure tree contribution — rank-decayed: earlier selections are more relevant
    for rank_idx, page_num in enumerate(structure_pages):
        structure_score = max(w_structure_base - rank_idx * 0.8, 1.0)
        page_scores[page_num] += structure_score

    # BM25 + Structure overlap boost — high confidence when both agree
    bm25_struct_overlap = bm25_page_set & structure_page_set
    for page_num in bm25_struct_overlap:
        page_scores[page_num] += w_overlap_bm25_struct

    # Three-channel agreement — strongest signal
    triple_overlap = bm25_page_set & table_page_set & structure_page_set
    for page_num in triple_overlap:
        page_scores[page_num] += w_triple_overlap

    # Financial statement page boost: pages with text-parsed financial tables
    for page in extraction_result.get("pages", []):
        for tbl in page.get("tables", []):
            if tbl.get("source") == "text_parsed":
                page_scores[page["page_num"]] += w_text_parsed_table

    # Add adjacent pages for context (±1 page for high-scoring pages)
    top_pages = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)[:5]
    for p in top_pages:
        for adj in [p - 1, p + 1]:
            if adj > 0 and adj not in page_scores:
                page_scores[adj] += 1.0  # low score for context pages

    # Sort by combined score, take top pages
    ranked_pages = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)

    # ── Reranking (Paper §3.3) ────────────────────────────────────────
    # Use cross-encoder for precise relevance scoring (mirrors base paper's Cohere rerank)
    # Falls back to LLM-based reranking if cross-encoder disabled
    if use_cross_encoder:
        print("        Using cross-encoder reranking...")
        reranked_pages = cross_encoder_rerank(question, ranked_pages[:15], extraction_result, top_k=5)
    else:
        reranked_pages = llm_rerank(question, ranked_pages[:15], extraction_result, model, top_k=5)
    # Merge: reranked top-5 first, then remaining by score
    remaining = [p for p in ranked_pages if p not in reranked_pages[:5]]
    final_ranked = reranked_pages[:5] + remaining
    selected_pages = final_ranked[:15]

    # ── Build context for LLM ───────────────────────────────────────────
    context_parts = []

    # Build page → section mapping from tree for metadata enrichment
    page_section_map = {}
    if tree_structure:
        _build_page_section_map(tree_structure, page_section_map)

    # Add page content with section heading and tables preserved as markdown
    for p in sorted(selected_pages):
        page_content = _get_page_with_tables(extraction_result, p)
        if page_content:
            section = page_section_map.get(p, "")
            bm25_score = round(bm25_scores.get(p, 0), 2)
            header = f"--- Page {p}"
            if section:
                header += f" | Section: {section}"
            if bm25_score > 0:
                header += f" | BM25: {bm25_score}"
            header += " ---"
            context_parts.append(f"{header}\n{page_content}")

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

    # ── Skip answer generation if only retrieval metrics needed ──────────
    if skip_answer:
        return {
            'question': question,
            'answer': '[skipped]',
            'confidence': 'unknown',
            'reasoning': '',
            'source_pages': sorted(selected_pages),
            'key_figures': [],
            'retrieval_details': {
                'bm25_pages': bm25_pages[:5],
                'structure_pages': structure_pages[:10],
                'table_pages': table_pages[:5],
                'fused_pages': sorted(selected_pages),
                'page_rankings': final_ranked[:10],
                'reranked_top5': reranked_pages[:5],
                'reranker': 'cross_encoder' if use_cross_encoder else 'llm',
            }
        }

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
            'reasoning': '',
            'source_pages': sorted(selected_pages),
            'key_figures': [],
            'retrieval_details': {
                'bm25_pages': bm25_pages[:5],
                'structure_pages': structure_pages[:10],
                'table_pages': table_pages[:5],
                'fused_pages': sorted(selected_pages),
                'page_rankings': final_ranked[:10],
                'reranked_top5': reranked_pages[:5],
                'reranker': 'cross_encoder' if use_cross_encoder else 'llm',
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
        'reasoning': '',
        'source_pages': result.get('source_pages', sorted(selected_pages)),
        'key_figures': result.get('key_figures', []),
        'retrieval_details': {
            'bm25_pages': bm25_pages[:5],
            'structure_pages': structure_pages[:10],
            'table_pages': table_pages[:5],
            'fused_pages': sorted(selected_pages),
            'page_rankings': final_ranked[:10],
            'reranked_top5': reranked_pages[:5],
            'reranker': 'cross_encoder' if use_cross_encoder else 'llm',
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
    # Look for the last "--- Page N" marker
    last_page_marker = truncated.rfind("\n--- Page ")
    if last_page_marker > max_chars * 0.6:  # don't lose too much
        truncated = truncated[:last_page_marker]

    return truncated + "\n... (remaining pages truncated for context window)"


def _build_page_section_map(nodes: list, page_map: dict, parent_title: str = ""):
    """Map page numbers to their most specific section title from the tree."""
    for node in nodes:
        title = node.get("title", "")
        start = node.get("start_index", 0)
        end = node.get("end_index", start)
        for p in range(start, end + 1):
            page_map[p] = title
        if node.get("nodes"):
            _build_page_section_map(node["nodes"], page_map, title)


def _get_page_with_tables(extraction_result: dict, page_num: int) -> str:
    """Get page content with tables rendered as structured markdown,
    enriched with metadata for better LLM context."""
    for page in extraction_result.get("pages", []):
        if page["page_num"] == page_num:
            parts = []
            if page.get("text"):
                parts.append(page["text"])
            for table in page.get("tables", []):
                scale_note = f" [scale: {table['scale']}]" if table.get("scale") else ""
                parts.append(f"\n[Table {table['table_id']}{scale_note}]\n{table['markdown']}")
                # Include footnotes inline with their table
                if table.get("footnotes"):
                    fn_lines = [f"  {fn['marker']} {fn['text']}" for fn in table['footnotes']]
                    parts.append("Footnotes:\n" + "\n".join(fn_lines))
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
    tree_list = structure if isinstance(structure, list) else [structure]
    bm25 = build_bm25_index(extraction_result, tree_structure=tree_list)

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
