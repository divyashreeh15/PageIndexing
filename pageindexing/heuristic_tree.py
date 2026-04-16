"""
Heuristic tree builder for SEC 10-K and 10-Q filings.

Builds a page-level hierarchical structure using regex pattern matching
on section headings (PART I-IV, Item 1-16, etc.) — ZERO LLM calls.

Indexing is instant and free, saving all LLM budget for queries.
"""

import re
from .pdf_parser import get_page_tokens, get_pdf_name
from .utils import format_structure, write_node_id


# ── Standard 10-K Section Patterns ───────────────────────────────────────────

# Part headings: PART I, PART II, etc.
_PART_RE = re.compile(
    r'^\s*PART\s+([IVX]+)\b',
    re.MULTILINE | re.IGNORECASE,
)

# Item headings: Item 1., Item 1A., Item 7A., Item 15.
# Requires period directly after item number — avoids matching "Item 1 1." (broken Item 11)
_ITEM_RE = re.compile(
    r'^\s*Item\s+(\d+[A-Z]?)\.\s+(.*)',
    re.MULTILINE | re.IGNORECASE,
)

# Financial statement headings (expanded patterns)
_FIN_STMT_RE = re.compile(
    r'^\s*(CONSOLIDATED\s+(?:BALANCE\s+SHEETS?|STATEMENTS?\s+OF\s+(?:INCOME|OPERATIONS|CASH\s+FLOWS?|COMPREHENSIVE\s+(?:INCOME|LOSS)|EQUITY|STOCKHOLDERS|CHANGES\s+IN)))',
    re.MULTILINE | re.IGNORECASE,
)

# Notes to financial statements
_NOTES_RE = re.compile(
    r'^\s*(NOTES?\s+TO\s+(?:CONSOLIDATED\s+)?FINANCIAL\s+STATEMENTS?)',
    re.MULTILINE | re.IGNORECASE,
)

# Individual note headings (e.g., "Note 1. Summary of Significant Accounting Policies")
_NOTE_ITEM_RE = re.compile(
    r'^\s*(?:Note|NOTE)\s+(\d+)[.\s:\-–—]+\s*(.+)',
    re.MULTILINE,
)

# Signatures section
_SIGNATURES_RE = re.compile(
    r'^\s*(SIGNATURES?)\s*$',
    re.MULTILINE | re.IGNORECASE,
)

# Exhibits and schedules
_EXHIBITS_RE = re.compile(
    r'^\s*(EXHIBIT(?:S)?\s+(?:AND\s+FINANCIAL\s+STATEMENT\s+)?(?:INDEX|LIST)?|SCHEDULE\s+[IVX\d]+)',
    re.MULTILINE | re.IGNORECASE,
)

# Sub-section headings within items (bold/caps patterns common in 10-Ks)
_SUBSECTION_RE = re.compile(
    r'^([A-Z][A-Z\s&,\-]{10,60})$',  # All-caps lines (likely sub-headings)
    re.MULTILINE,
)

# Part number → structure code mapping
_PART_MAP = {
    'I': '1', 'II': '2', 'III': '3', 'IV': '4',
}

# Item → parent part (standard 10-K layout)
_ITEM_PART = {
    '1': 'I', '1A': 'I', '1B': 'I', '2': 'I', '3': 'I', '4': 'I',
    '5': 'II', '6': 'II', '7': 'II', '7A': 'II', '8': 'II',
    '9': 'II', '9A': 'II', '9B': 'II',
    '10': 'III', '11': 'III', '12': 'III', '13': 'III', '14': 'III',
    '15': 'IV', '16': 'IV',
}


def _normalize_title(raw: str) -> str:
    """Clean up extracted title text."""
    title = raw.strip()
    title = re.sub(r'\s{2,}', ' ', title)
    title = re.sub(r'\s*\d+\s*$', '', title)  # remove trailing page numbers
    title = title.rstrip('.')
    return title[:120]


def _detect_sections_on_page(page_text: str, page_num: int) -> list:
    """Find all section headings on a single page.
    Enhanced with detection of notes, signatures, exhibits, and sub-sections."""
    hits = []

    # Strip running headers (e.g. "Table of Contents" at top of every page)
    lines = page_text.split('\n')
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.lower() in ('table of contents', ''):
            continue
        clean_lines.append(line)
    clean_text = '\n'.join(clean_lines)

    if len(clean_text.strip()) < 30:
        return hits

    # Detect PART headings
    for m in _PART_RE.finditer(clean_text):
        part = m.group(1).upper()
        if part in _PART_MAP:
            hits.append({
                'type': 'part',
                'code': part,
                'structure': _PART_MAP[part],
                'title': f'PART {part}',
                'physical_index': page_num,
                'pos': m.start(),
            })

    # Detect Item headings
    for m in _ITEM_RE.finditer(clean_text):
        item_num = m.group(1).upper()
        raw_title = m.group(2)
        title = _normalize_title(raw_title)

        parent_part = _ITEM_PART.get(item_num)
        if parent_part and parent_part in _PART_MAP:
            parent_code = _PART_MAP[parent_part]
            structure_code = f'{parent_code}.{item_num}'
        else:
            structure_code = item_num

        full_title = f'Item {item_num}. {title}' if title else f'Item {item_num}'
        hits.append({
            'type': 'item',
            'code': item_num,
            'structure': structure_code,
            'title': full_title,
            'physical_index': page_num,
            'pos': m.start(),
        })

    # Detect consolidated financial statements
    for m in _FIN_STMT_RE.finditer(clean_text):
        title = _normalize_title(m.group(1))
        hits.append({
            'type': 'fin_stmt',
            'structure': None,  # assigned later
            'title': title,
            'physical_index': page_num,
            'pos': m.start(),
        })

    # Detect notes to financial statements header
    for m in _NOTES_RE.finditer(clean_text):
        title = _normalize_title(m.group(1))
        hits.append({
            'type': 'notes_header',
            'structure': None,  # assigned later
            'title': title,
            'physical_index': page_num,
            'pos': m.start(),
        })

    # Detect individual note items
    for m in _NOTE_ITEM_RE.finditer(clean_text):
        note_num = m.group(1)
        title = _normalize_title(m.group(2))
        hits.append({
            'type': 'note_item',
            'code': note_num,
            'structure': None,  # assigned later
            'title': f'Note {note_num}. {title}',
            'physical_index': page_num,
            'pos': m.start(),
        })

    # Detect signatures
    for m in _SIGNATURES_RE.finditer(clean_text):
        hits.append({
            'type': 'signatures',
            'structure': None,  # assigned later
            'title': 'SIGNATURES',
            'physical_index': page_num,
            'pos': m.start(),
        })

    # Detect exhibits/schedules
    for m in _EXHIBITS_RE.finditer(clean_text):
        title = _normalize_title(m.group(1))
        hits.append({
            'type': 'exhibits',
            'structure': None,  # assigned later
            'title': title,
            'physical_index': page_num,
            'pos': m.start(),
        })

    return hits


def _deduplicate(sections: list) -> list:
    """Remove duplicate section detections.
    When the same section is found on multiple pages (e.g., TOC + actual content),
    prefer the later occurrence which is more likely to be the actual section start.
    """
    # Group detections by their key
    groups = {}
    for sec in sections:
        key = (sec['type'], sec.get('code', sec['title'][:40]))
        if key not in groups:
            groups[key] = []
        groups[key].append(sec)

    result = []
    for key, detections in groups.items():
        if len(detections) == 1:
            result.append(detections[0])
        else:
            # Multiple detections of same section — prefer later page (actual content)
            # unless the later one is much later (might be a different mention)
            best = detections[-1]  # default: last occurrence
            # If first detection is on a TOC-like page (many headings on same page),
            # definitely use a later detection
            result.append(best)

    # Re-sort by page then position
    result.sort(key=lambda s: (s['physical_index'], s['pos']))
    return result


def _detect_toc_pages(page_list: list, all_sections: list) -> set:
    """
    Detect TOC pages using multiple heuristics:
    1. Pages with 5+ trailing page numbers (classic TOC format)
    2. Pages with 4+ detected section headings (listing page)
    3. Pages in the first 10% of document with many headings

    Returns set of page numbers to skip.
    """
    toc_pages = set()
    total_pages = len(page_list)

    for i, (text, _tokens) in enumerate(page_list):
        page_num = i + 1
        # Only check first 15% of document for TOC
        if page_num > max(10, total_pages * 0.15):
            break

        # Heuristic 1: Classic TOC format (trailing page numbers)
        if _is_toc_page(text):
            toc_pages.add(page_num)
            continue

        # Heuristic 2: Page has many section headings (likely a listing/index page)
        headings_on_page = sum(1 for s in all_sections if s['physical_index'] == page_num)
        if headings_on_page >= 4:
            toc_pages.add(page_num)

    return toc_pages


def _is_toc_page(page_text: str) -> bool:
    """Heuristic: check if a page is a table of contents listing.

    Detects actual TOC pages (with section names + page numbers) while
    ignoring pages that merely have "Table of Contents" as a running header.
    """
    lines = page_text.strip().split('\n')
    # Count lines that end with an isolated page number (e.g. "Business    3")
    lines_with_page_nums = 0
    for line in lines:
        stripped = line.strip()
        # Pattern: text followed by whitespace and a 1-3 digit number at end
        if re.search(r'\S\s{3,}\d{1,3}\s*$', stripped) and len(stripped) > 10:
            lines_with_page_nums += 1
    # An actual TOC page has 5+ entries with trailing page numbers
    return lines_with_page_nums >= 5


def _fix_parent_ranges(tree: list, doc_end: int):
    """Recursively fix parent node end_index to span all children."""
    for node in tree:
        if node.get('nodes'):
            _fix_parent_ranges(node['nodes'], doc_end)
            # Parent end = max child end
            child_end = max(c.get('end_index', 0) for c in node['nodes'])
            if child_end > node.get('end_index', 0):
                node['end_index'] = child_end
        # Ensure end >= start
        if node.get('end_index', 0) < node.get('start_index', 0):
            node['end_index'] = node['start_index']


def _build_tree(flat: list, total_pages: int) -> list:
    """Convert flat section list into nested tree with correct page ranges.

    Uses structure codes (e.g. '2.7A') to determine parent-child nesting.
    """
    # Build nodes dict
    nodes = {}
    root_nodes = []

    for item in flat:
        code = item['structure']
        node = {
            'title': item['title'],
            'start_index': item['physical_index'],
            'end_index': None,  # computed below
            'nodes': [],
        }
        nodes[code] = node

        # Find parent by removing last level
        parts = str(code).split('.') if code else []
        parent_key = '.'.join(parts[:-1]) if len(parts) > 1 else None

        if parent_key and parent_key in nodes:
            nodes[parent_key]['nodes'].append(node)
        else:
            root_nodes.append(node)

    # Compute end_index for leaf nodes (those without children at this point)
    # = next sibling's start - 1, or parent's natural end, or doc end
    all_nodes_flat = []

    def _flatten(node_list, depth=0):
        for n in node_list:
            all_nodes_flat.append((n, depth))
            if n.get('nodes'):
                _flatten(n['nodes'], depth + 1)

    _flatten(root_nodes)

    # Assign end_index based on document order
    for i, (node, _depth) in enumerate(all_nodes_flat):
        if node['end_index'] is not None:
            continue
        # Find the next node at same or higher level
        for j in range(i + 1, len(all_nodes_flat)):
            next_node, next_depth = all_nodes_flat[j]
            if next_depth <= _depth:
                node['end_index'] = next_node['start_index'] - 1
                break
        if node['end_index'] is None:
            node['end_index'] = total_pages

    # Fix: parent end_index should span all children
    _fix_parent_ranges(root_nodes, total_pages)

    # Ensure end >= start
    for node, _ in all_nodes_flat:
        if node['end_index'] < node['start_index']:
            node['end_index'] = node['start_index']

    # Clean empty nodes lists
    def _clean(node_list):
        for n in node_list:
            if n.get('nodes'):
                _clean(n['nodes'])
            else:
                n.pop('nodes', None)

    _clean(root_nodes)

    return root_nodes


def build_heuristic_tree(pdf_path: str) -> dict:
    """
    Build a hierarchical tree from a 10-K/10-Q PDF using regex section detection.
    Zero LLM calls — instant and free.

    Returns dict matching the format of build_tree_index():
    {
        "doc_name": "...",
        "structure": [ { "title": ..., "start_index": ..., "end_index": ..., "nodes": [...] } ]
    }
    """
    print(f"Parsing PDF: {pdf_path}")
    page_list = get_page_tokens(pdf_path)
    total_pages = len(page_list)
    print(f"  Total pages: {total_pages}")

    # Phase 1: Scan ALL pages for section headings (including TOC)
    all_sections_raw = []
    for i, (text, _tokens) in enumerate(page_list):
        page_num = i + 1
        hits = _detect_sections_on_page(text, page_num)
        all_sections_raw.extend(hits)

    # Phase 2: Detect TOC pages using heading density + classic heuristics
    toc_pages = _detect_toc_pages(page_list, all_sections_raw)
    if toc_pages:
        print(f"  TOC/index pages detected: {sorted(toc_pages)} (skipped for section detection)")

    # Phase 3: Filter out headings from TOC pages, then deduplicate
    all_sections = [s for s in all_sections_raw if s['physical_index'] not in toc_pages]
    all_sections = _deduplicate(all_sections)
    all_sections.sort(key=lambda s: (s['physical_index'], s['pos']))

    print(f"  Detected {len(all_sections)} section headings")

    if not all_sections:
        print("  WARNING: No section headings found, creating flat structure")
        flat = [{
            'structure': '1',
            'title': get_pdf_name(pdf_path),
            'physical_index': 1,
        }]
    else:
        flat = []

        # Add preface if document starts before first section
        first_section_page = all_sections[0]['physical_index']
        if first_section_page > 1:
            flat.append({
                'structure': '0',
                'title': 'Cover & Table of Contents',
                'physical_index': 1,
            })

        # Assign structure codes for financial statements under Item 8
        fin_stmt_counter = 0
        item8_code = None
        notes_code = None
        note_counter = 0
        sig_counter = 0
        exhibit_counter = 0

        for sec in all_sections:
            if sec['type'] == 'item' and sec['code'] == '8':
                item8_code = sec['structure']
            if sec['type'] == 'fin_stmt' and item8_code:
                fin_stmt_counter += 1
                sec['structure'] = f'{item8_code}.{fin_stmt_counter}'
            if sec['type'] == 'notes_header' and item8_code:
                fin_stmt_counter += 1
                sec['structure'] = f'{item8_code}.{fin_stmt_counter}'
                notes_code = sec['structure']
            if sec['type'] == 'note_item':
                if notes_code:
                    note_counter += 1
                    sec['structure'] = f'{notes_code}.{note_counter}'
                elif item8_code:
                    note_counter += 1
                    sec['structure'] = f'{item8_code}.N{note_counter}'
            if sec['type'] == 'signatures':
                sig_counter += 1
                sec['structure'] = f'5.{sig_counter}'  # After Part IV
            if sec['type'] == 'exhibits':
                exhibit_counter += 1
                # Under Part IV if available, otherwise standalone
                sec['structure'] = f'4.E{exhibit_counter}'

        all_sections = [s for s in all_sections if s.get('structure') is not None]

        for sec in all_sections:
            flat.append({
                'structure': sec['structure'],
                'title': sec['title'],
                'physical_index': sec['physical_index'],
            })

    # Phase 3: Build nested tree with correct page ranges
    tree = _build_tree(flat, total_pages)

    # Assign node IDs
    write_node_id(tree)

    # Format
    order = ['title', 'node_id', 'start_index', 'end_index', 'nodes']
    tree = format_structure(tree, order)

    # Print section summary
    for section in flat:
        print(f"    {section.get('structure', '?'):>6}  {section['title']:<60} (page {section['physical_index']})")

    result = {
        'doc_name': get_pdf_name(pdf_path),
        'structure': tree,
    }
    return result
