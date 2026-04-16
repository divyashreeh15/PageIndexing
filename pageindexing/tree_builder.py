"""
Hierarchical tree index builder.
Generates a PageIndex-style tree structure from PDF documents using LLM reasoning.
No vector database -- uses document structure + LLM reasoning for indexing.
"""

import asyncio
import copy
import json
import logging
import re

from .llm import llm_completion, llm_acompletion, count_tokens
from .utils import (
    extract_json, pages_to_groups, convert_physical_index, convert_page_to_int,
    list_to_tree, post_processing, write_node_id, add_node_text,
    format_structure, JsonLogger, ConfigLoader,
)
from .pdf_parser import get_page_tokens, get_pdf_name

logger = logging.getLogger(__name__)


# ── TOC Detection ─────────────────────────────────────────────────────────────

def detect_toc_on_page(content: str, model: str) -> str:
    """Detect if a single page contains a table of contents."""
    # Truncate to first 2000 chars to save tokens
    truncated = content[:2000]
    prompt = f"""Detect if this text is a table of contents. Abstract/summary/figure lists are NOT tables of contents.

Text: {truncated}

Return JSON: {{"toc_detected": "yes" or "no"}}"""

    response = llm_completion(model=model, prompt=prompt, max_tokens=100)
    result = extract_json(response)
    return result.get('toc_detected', 'no')


def find_toc_pages(page_list: list, model: str, max_check: int = 20) -> list[int]:
    """Scan initial pages to find which ones contain a table of contents."""
    last_was_toc = False
    toc_pages = []
    consecutive_non_toc = 0

    for i in range(min(len(page_list), max_check)):
        print(f"    Checking page {i + 1} for TOC...")
        detected = detect_toc_on_page(page_list[i][0], model)
        if detected == 'yes':
            toc_pages.append(i)
            last_was_toc = True
            consecutive_non_toc = 0
        else:
            consecutive_non_toc += 1
            if last_was_toc:
                # Found end of TOC section
                break
            if consecutive_non_toc >= 3 and not toc_pages:
                # No TOC in first 3 pages, skip ahead to check around typical TOC locations
                break

    return toc_pages


def detect_page_numbers_in_toc(toc_content: str, model: str) -> str:
    """Check if the TOC contains page number references."""
    # Only send first 1500 chars to save tokens
    truncated = toc_content[:1500]
    prompt = f"""Does this table of contents include page numbers?

Text: {truncated}

Return JSON: {{"page_index_given_in_toc": "yes" or "no"}}"""

    response = llm_completion(model=model, prompt=prompt, max_tokens=100)
    result = extract_json(response)
    return result.get('page_index_given_in_toc', 'no')


def extract_toc_content(page_list: list, toc_page_indices: list) -> str:
    """Concatenate TOC page text contents."""
    toc_text = ""
    for idx in toc_page_indices:
        toc_text += page_list[idx][0] + "\n"
    # Replace long dot sequences with colons (common in TOCs)
    toc_text = re.sub(r'\.{5,}', ': ', toc_text)
    toc_text = re.sub(r'(?:\. ){5,}\.?', ': ', toc_text)
    return toc_text


# ── TOC Transformation ────────────────────────────────────────────────────────

def transform_toc_to_json(toc_content: str, model: str) -> list:
    """Transform raw TOC text into structured JSON. Handles truncated responses."""
    prompt = f"""You are given a table of contents. Transform it into a JSON array.

Structure is the numeric hierarchy index (e.g., 1, 1.1, 1.2, 2, 2.1).
Only include MAJOR sections (Parts, Items, main headings). Skip sub-sub-sections to keep it concise.

Return a JSON array directly:
[
    {{"structure": "1", "title": "PART I", "page": 5}},
    {{"structure": "1.1", "title": "Item 1. Business", "page": 5}},
    ...
]

Given table of contents:
{toc_content}

Return ONLY the JSON array. Be concise - include only the most important sections."""

    response, finish_reason = llm_completion(
        model=model, prompt=prompt, return_finish_reason=True
    )

    result = extract_json(response)

    # Handle various response formats
    if isinstance(result, dict) and 'table_of_contents' in result:
        return convert_page_to_int(result['table_of_contents'])
    elif isinstance(result, list):
        return convert_page_to_int(result)
    return []


# ── Structure Generation (No TOC) ────────────────────────────────────────────

def generate_structure_init(text: str, model: str) -> list:
    """Generate initial tree structure from document text when no TOC exists."""
    prompt = f"""You are an expert in extracting hierarchical tree structure from documents.
Generate the tree structure of this document.

The structure variable is the numeric hierarchy index (1, 1.1, 1.2, 2, etc.).
Extract original titles from the text.

The text contains tags like <page_X> and </page_X> marking page boundaries.
For physical_index, extract the page tag where each section starts.

Return JSON array:
[
    {{
        "structure": "<hierarchy index>",
        "title": "<section title>",
        "physical_index": "<page_X>"
    }}
]

Given text:
{text}

Return only the JSON array."""

    response, finish_reason = llm_completion(
        model=model, prompt=prompt, return_finish_reason=True
    )
    if finish_reason == 'finished':
        return extract_json(response)
    raise Exception(f'Generation incomplete: {finish_reason}')


def generate_structure_continue(previous_structure: list, text: str, model: str) -> list:
    """Continue generating tree structure for the next part of the document."""
    prompt = f"""You are an expert in extracting hierarchical tree structure.
You have a tree structure from the previous part and text from the current part.
Continue the tree structure to include the current part.

Structure is the numeric hierarchy index (1, 1.1, 1.2, etc.).
The text contains <page_X> and </page_X> tags marking page boundaries.

Previous structure:
{json.dumps(previous_structure, indent=2)}

Current text:
{text}

Return only the ADDITIONAL entries as a JSON array. Do not repeat previous entries."""

    response, finish_reason = llm_completion(
        model=model, prompt=prompt, return_finish_reason=True
    )
    if finish_reason == 'finished':
        return extract_json(response)
    raise Exception(f'Generation incomplete: {finish_reason}')


# ── Page Number Assignment ────────────────────────────────────────────────────

def assign_page_numbers(text: str, structure: list, model: str) -> list:
    """Given document text and TOC structure, find where each section starts."""
    prompt = f"""You are given a JSON structure of sections and a partial document.
Check if each section starts in this document segment.

The text contains <page_X> and </page_X> tags marking page boundaries.

For each section found, set physical_index to the page tag. For sections not found, set it to null.

Return JSON array:
[
    {{
        "structure": "<hierarchy index>",
        "title": "<section title>",
        "physical_index": "<page_X>" or null
    }}
]

Document segment:
{text}

Sections:
{json.dumps(structure, indent=2)}

Return only the JSON array."""

    response = llm_completion(model=model, prompt=prompt)
    return extract_json(response)


# ── Verification ──────────────────────────────────────────────────────────────

async def verify_title_on_page(item: dict, page_list: list, start_index: int, model: str) -> dict:
    """Verify that a section title actually appears on its assigned page."""
    title = item.get('title', '')
    page_num = item.get('physical_index')

    if page_num is None or page_num < start_index:
        return {'list_index': item.get('list_index'), 'answer': 'no', 'title': title}

    list_idx = page_num - start_index
    if list_idx < 0 or list_idx >= len(page_list):
        return {'list_index': item.get('list_index'), 'answer': 'no', 'title': title}

    page_text = page_list[list_idx][0]

    prompt = f"""Check if the section "{title}" appears or starts on this page.
Do fuzzy matching -- ignore spacing differences.

Page text: {page_text}

Return JSON:
{{
    "thinking": "<reasoning>",
    "answer": "yes" or "no"
}}
Return only the JSON."""

    response = await llm_acompletion(model=model, prompt=prompt)
    result = extract_json(response)
    answer = result.get('answer', 'no')
    return {'list_index': item.get('list_index'), 'answer': answer, 'title': title, 'page_number': page_num}


async def verify_structure(page_list: list, structure: list, start_index: int = 1, model: str = None) -> tuple:
    """Verify all structure items and return accuracy + incorrect items."""
    tasks = []
    for idx, item in enumerate(structure):
        if item.get('physical_index') is not None:
            item_copy = item.copy()
            item_copy['list_index'] = idx
            tasks.append(verify_title_on_page(item_copy, page_list, start_index, model))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    results = [r for r in results if not isinstance(r, Exception)]

    correct = sum(1 for r in results if r['answer'] == 'yes')
    incorrect = [r for r in results if r['answer'] != 'yes']
    accuracy = correct / len(results) if results else 0

    print(f"  Verification accuracy: {accuracy * 100:.1f}%")
    return accuracy, incorrect


async def fix_incorrect_items(structure: list, page_list: list, incorrect: list,
                               start_index: int = 1, model: str = None, log: JsonLogger = None) -> tuple:
    """Attempt to fix incorrectly assigned page numbers."""
    incorrect_indices = {item['list_index'] for item in incorrect}

    async def fix_one(item):
        idx = item['list_index']
        if idx < 0 or idx >= len(structure):
            return {'list_index': idx, 'is_valid': False}

        # Find surrounding correct pages for context
        prev_page = start_index
        for i in range(idx - 1, -1, -1):
            if i not in incorrect_indices and structure[i].get('physical_index'):
                prev_page = structure[i]['physical_index']
                break

        next_page = len(page_list) + start_index - 1
        for i in range(idx + 1, len(structure)):
            if i not in incorrect_indices and structure[i].get('physical_index'):
                next_page = structure[i]['physical_index']
                break

        # Build context from surrounding pages
        context_parts = []
        for p in range(max(prev_page, start_index), min(next_page + 1, len(page_list) + start_index)):
            list_idx = p - start_index
            if 0 <= list_idx < len(page_list):
                context_parts.append(f"<page_{p}>\n{page_list[list_idx][0]}\n</page_{p}>\n")

        context = "".join(context_parts)

        prompt = f"""Find the page where section "{item['title']}" starts in this document.

The text contains <page_X> and </page_X> tags marking page boundaries.

Document:
{context}

Return JSON:
{{
    "thinking": "<reasoning about which page contains this section>",
    "physical_index": "<page_X>"
}}
Return only the JSON."""

        response = await llm_acompletion(model=model, prompt=prompt)
        result = extract_json(response)
        new_page = convert_physical_index(result.get('physical_index', ''))

        # Verify the fix
        if new_page and isinstance(new_page, int):
            check_item = item.copy()
            check_item['physical_index'] = new_page
            check_result = await verify_title_on_page(check_item, page_list, start_index, model)
            return {'list_index': idx, 'physical_index': new_page, 'is_valid': check_result['answer'] == 'yes'}

        return {'list_index': idx, 'is_valid': False}

    tasks = [fix_one(item) for item in incorrect]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    results = [r for r in results if not isinstance(r, Exception)]

    still_incorrect = []
    for result in results:
        if result.get('is_valid'):
            idx = result['list_index']
            if 0 <= idx < len(structure):
                structure[idx]['physical_index'] = result['physical_index']
        else:
            still_incorrect.append(result)

    return structure, still_incorrect


async def fix_with_retries(structure, page_list, incorrect, start_index=1, max_attempts=3, model=None, log=None):
    """Retry fixing incorrect items up to max_attempts times."""
    current_incorrect = incorrect
    for attempt in range(max_attempts):
        if not current_incorrect:
            break
        print(f"  Fix attempt {attempt + 1}: {len(current_incorrect)} items")
        structure, current_incorrect = await fix_incorrect_items(
            structure, page_list, current_incorrect, start_index, model, log
        )
    return structure, current_incorrect


# ── Check Title Appearance at Start ───────────────────────────────────────────

async def check_title_at_start(title: str, page_text: str, model: str) -> str:
    """Check if a section title appears at the beginning of a page."""
    prompt = f"""Check if the section "{title}" starts at the BEGINNING of this page text.
If other content appears before this section title, answer "no".

Page text: {page_text}

Return JSON:
{{
    "thinking": "<reasoning>",
    "start_begin": "yes" or "no"
}}
Return only the JSON."""

    response = await llm_acompletion(model=model, prompt=prompt)
    result = extract_json(response)
    return result.get('start_begin', 'no')


async def check_all_titles_at_start(structure: list, page_list: list, model: str):
    """Check all structure items for whether their sections start at page beginning."""
    tasks = []
    valid_items = []

    for item in structure:
        if item.get('physical_index') is not None:
            page_idx = item['physical_index'] - 1
            if 0 <= page_idx < len(page_list):
                tasks.append(check_title_at_start(item['title'], page_list[page_idx][0], model))
                valid_items.append(item)
            else:
                item['appear_start'] = 'no'
        else:
            item['appear_start'] = 'no'

    results = await asyncio.gather(*tasks, return_exceptions=True)
    for item, result in zip(valid_items, results):
        item['appear_start'] = result if isinstance(result, str) else 'no'

    return structure


# ── Large Node Subdivision ────────────────────────────────────────────────────

async def subdivide_large_node(node: dict, page_list: list, opt, log: JsonLogger):
    """Recursively subdivide nodes that are too large."""
    if not node.get('start_index') or not node.get('end_index'):
        return node

    node_pages = page_list[node['start_index'] - 1:node['end_index']]
    token_count = sum(p[1] for p in node_pages)

    if (node['end_index'] - node['start_index'] > opt.max_page_num_each_node
            and token_count >= opt.max_token_num_each_node):

        print(f"  Subdividing large node: '{node['title']}' "
              f"(pages {node['start_index']}-{node['end_index']}, {token_count} tokens)")

        sub_structure = await build_structure_from_pages(
            node_pages, mode='no_toc', start_index=node['start_index'], opt=opt, log=log
        )
        sub_structure = await check_all_titles_at_start(sub_structure, page_list, opt.model)
        valid_items = [item for item in sub_structure if item.get('physical_index') is not None]

        if valid_items:
            if valid_items[0]['title'].strip() == node['title'].strip():
                node['nodes'] = post_processing(valid_items[1:], node['end_index'])
                node['end_index'] = valid_items[1]['start_index'] if len(valid_items) > 1 else node['end_index']
            else:
                node['nodes'] = post_processing(valid_items, node['end_index'])
                node['end_index'] = valid_items[0]['start_index'] if valid_items else node['end_index']

    if node.get('nodes'):
        tasks = [subdivide_large_node(child, page_list, opt, log) for child in node['nodes']]
        await asyncio.gather(*tasks)

    return node


# ── Main Building Pipeline ────────────────────────────────────────────────────

async def build_structure_from_pages(page_list, mode='no_toc', toc_content=None,
                                      toc_pages=None, start_index=1, opt=None, log=None):
    """Core pipeline: generate structure from pages, verify, and fix."""

    # Prepare tagged page content
    page_contents = []
    token_lengths = []
    for i, (text, tokens) in enumerate(page_list):
        page_num = start_index + i
        tagged = f"<page_{page_num}>\n{text}\n</page_{page_num}>\n\n"
        page_contents.append(tagged)
        token_lengths.append(tokens)

    groups = pages_to_groups(page_contents, token_lengths)
    print(f"  Split into {len(groups)} groups for processing")

    if mode == 'with_toc' and toc_content:
        # Transform TOC to JSON, then assign page numbers
        toc_json = transform_toc_to_json(toc_content, opt.model)
        structure = toc_json
        for group in groups:
            structure = assign_page_numbers(group, structure, opt.model)
    elif mode == 'no_toc_with_structure' and toc_content:
        toc_json = transform_toc_to_json(toc_content, opt.model)
        structure = toc_json
        for group in groups:
            structure = assign_page_numbers(group, structure, opt.model)
    else:
        # Generate from scratch
        structure = generate_structure_init(groups[0], opt.model)
        for group in groups[1:]:
            additional = generate_structure_continue(structure, group, opt.model)
            if isinstance(additional, list):
                structure.extend(additional)

    # Convert physical indices to integers
    structure = convert_physical_index(structure)

    # Filter out items without valid page references
    structure = [item for item in structure if isinstance(item, dict) and item.get('physical_index') is not None]

    # Validate page numbers are within document bounds
    max_page = len(page_list) + start_index - 1
    for item in structure:
        if item.get('physical_index') and item['physical_index'] > max_page:
            item['physical_index'] = None
    structure = [item for item in structure if item.get('physical_index') is not None]

    # Verify and fix
    accuracy, incorrect = await verify_structure(page_list, structure, start_index, opt.model)

    if accuracy == 1.0:
        return structure

    if accuracy > 0.5 and incorrect:
        structure, remaining = await fix_with_retries(
            structure, page_list, incorrect, start_index, max_attempts=3, model=opt.model, log=log
        )
        return structure

    # If accuracy is too low with TOC, fall back to no-TOC mode
    if mode == 'with_toc':
        print("  Low accuracy with TOC, falling back to structure-only mode...")
        return await build_structure_from_pages(
            page_list, mode='no_toc_with_structure', toc_content=toc_content,
            start_index=start_index, opt=opt, log=log
        )
    elif mode == 'no_toc_with_structure':
        print("  Low accuracy, falling back to no-TOC mode...")
        return await build_structure_from_pages(
            page_list, mode='no_toc', start_index=start_index, opt=opt, log=log
        )

    return structure


async def _tree_parser(page_list: list, opt, log: JsonLogger):
    """Full tree parsing pipeline: detect TOC -> build structure -> verify -> subdivide."""

    # Step 1: Detect TOC
    print("Step 1: Detecting table of contents...")
    toc_pages = find_toc_pages(page_list, opt.model, opt.toc_check_page_num)

    if toc_pages:
        print(f"  TOC found on pages: {[p + 1 for p in toc_pages]}")
        toc_content = extract_toc_content(page_list, toc_pages)
        has_page_nums = detect_page_numbers_in_toc(toc_content, opt.model)
        mode = 'with_toc' if has_page_nums == 'yes' else 'no_toc_with_structure'
        print(f"  TOC has page numbers: {has_page_nums}")
    else:
        print("  No TOC found, generating structure from scratch")
        toc_content = None
        mode = 'no_toc'

    # Step 2: Build structure
    print("Step 2: Building hierarchical structure...")
    structure = await build_structure_from_pages(
        page_list, mode=mode, toc_content=toc_content,
        toc_pages=toc_pages, start_index=1, opt=opt, log=log
    )

    # Add preface if document starts before first section
    if structure and structure[0].get('physical_index', 1) > 1:
        structure.insert(0, {
            'structure': '0',
            'title': 'Preface',
            'physical_index': 1,
        })

    # Step 3: Check title positions
    print("Step 3: Verifying section boundaries...")
    structure = await check_all_titles_at_start(structure, page_list, opt.model)

    # Step 4: Build tree
    valid_items = [item for item in structure if item.get('physical_index') is not None]
    tree = post_processing(valid_items, len(page_list))

    # Step 5: Subdivide large nodes
    print("Step 4: Subdividing large sections...")
    tasks = [subdivide_large_node(node, page_list, opt, log) for node in tree]
    await asyncio.gather(*tasks)

    return tree


def build_tree_index(pdf_path: str, opt=None) -> dict:
    """
    Main entry point: build a hierarchical tree index from a PDF.
    Returns a dict with doc_name, doc_description, and structure.
    """
    if opt is None:
        opt = ConfigLoader().load()

    log = JsonLogger(pdf_path)
    print(f"Parsing PDF: {pdf_path}")
    page_list = get_page_tokens(pdf_path, model=opt.model)
    print(f"  Total pages: {len(page_list)}")
    print(f"  Total tokens: {sum(p[1] for p in page_list)}")
    log.info({'total_pages': len(page_list), 'total_tokens': sum(p[1] for p in page_list)})

    async def _build():
        tree = await _tree_parser(page_list, opt, log)

        # Assign node IDs
        if opt.if_add_node_id == 'yes':
            write_node_id(tree)

        # Add text content
        if opt.if_add_node_text == 'yes' or opt.if_add_node_summary == 'yes':
            add_node_text(tree, page_list)

        # Generate summaries (imported here to avoid circular imports)
        if opt.if_add_node_summary == 'yes':
            from .summarizer import generate_summaries
            await generate_summaries(tree, model=opt.model)

            # Remove text if not requested
            if opt.if_add_node_text != 'yes':
                from .utils import remove_fields
                # Only remove from the output, keep structure
                pass

        # Generate document description
        doc_description = ""
        if opt.if_add_doc_description == 'yes':
            from .summarizer import generate_doc_description
            doc_description = generate_doc_description(tree, opt.model)

        # Format output
        order = ['title', 'node_id', 'start_index', 'end_index', 'summary', 'text', 'nodes']
        tree = format_structure(tree, order)

        result = {
            'doc_name': get_pdf_name(pdf_path),
            'structure': tree,
        }
        if doc_description:
            result['doc_description'] = doc_description

        # Clean text if not requested
        if opt.if_add_node_text != 'yes':
            result['structure'] = remove_fields(tree, fields=['text'])

        return result

    return asyncio.run(_build())
