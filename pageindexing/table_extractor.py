"""
Table-aware PDF extraction using pdfplumber.
Preserves table structure (rows, columns, headers) that vector embeddings destroy.
Also extracts narrative text separately so tables don't get mangled into prose.

Enhanced with:
- Cell coordinate preservation for footnote tracking
- Multi-line cell and merged cell handling
- Financial-domain cell cleanup (currencies, negatives, scales)
- Footnote detection and linking
"""

import os
import re
import json
import logging
from typing import Optional

from .financial_cleanup import (
    clean_table_text,
    clean_extracted_text,
    detect_footnotes,
    annotate_number_scales,
    normalize_parenthetical_negatives,
)
from .pdf_parser import text_to_markdown

logger = logging.getLogger(__name__)

try:
    import pdfplumber
except ImportError:
    pdfplumber = None
    logger.warning("pdfplumber not installed. Install with: pip install pdfplumber")


def extract_tables_and_text(pdf_path: str) -> dict:
    """
    Extract tables AND narrative text from a PDF, keeping them separate.

    Enhanced with:
    - Cell coordinate tracking (bbox per table and per cell)
    - Footnote detection and linkage to tables
    - Financial-domain cell cleanup
    - Number scale detection (e.g., "(in millions)")

    Returns:
        {
            "pages": [
                {
                    "page_num": 1,
                    "text": "narrative text without table content...",
                    "tables": [
                        {
                            "table_id": "p1_t1",
                            "markdown": "| Header | Col2 |\\n|---|---|\\n| val | val |",
                            "headers": ["Header", "Col2"],
                            "rows": [["val", "val"]],
                            "bbox": [x0, y0, x1, y1],
                            "cell_coordinates": [[{"text": "val", "bbox": [x,y,x2,y2]}]],
                            "scale": "millions" or null,
                            "footnotes": [{"marker": "(1)", "text": "..."}]
                        }
                    ],
                    "footnotes": [{"marker": "(1)", "text": "..."}]
                }
            ],
            "table_registry": [...]  # flat list of all tables with page context
        }
    """
    if pdfplumber is None:
        raise ImportError("pdfplumber is required for table extraction. Run: pip install pdfplumber")

    result = {"pages": [], "table_registry": []}

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_data = {
                "page_num": page_num,
                "text": "",
                "tables": [],
                "footnotes": [],
            }

            # Extract tables first
            found_tables = page.find_tables() or []
            table_bboxes = []

            for tbl_idx, found_tbl in enumerate(found_tables):
                table = found_tbl.extract()
                if not table or len(table) < 2:
                    continue

                bbox = list(found_tbl.bbox) if found_tbl.bbox else None
                if bbox:
                    table_bboxes.append(found_tbl.bbox)

                # Extract cell coordinates for footnote tracking
                cell_coordinates = _extract_cell_coordinates(found_tbl, page)

                # Clean cells with financial-domain rules
                cleaned = []
                for row in table:
                    cleaned_row = []
                    for cell in row:
                        cell_text = clean_table_text(cell)
                        cleaned_row.append(cell_text)
                    cleaned.append(cleaned_row)

                # Handle merged header rows (common in financial tables)
                headers, data_rows = _detect_headers(cleaned)

                # Detect number scale from header or nearby text
                scale = _detect_table_scale(headers, data_rows, page, bbox)

                # Convert to markdown with scale annotation
                markdown = _table_to_markdown(headers, data_rows, scale)

                table_id = f"p{page_num}_t{tbl_idx + 1}"
                table_entry = {
                    "table_id": table_id,
                    "page_num": page_num,
                    "markdown": markdown,
                    "headers": headers,
                    "rows": data_rows,
                    "scale": scale,
                }
                if bbox:
                    table_entry["bbox"] = bbox
                if cell_coordinates:
                    table_entry["cell_coordinates"] = cell_coordinates

                page_data["tables"].append(table_entry)
                result["table_registry"].append(table_entry)

            # Extract text, excluding table regions
            if table_bboxes:
                text = _extract_text_outside_tables(page, table_bboxes)
            else:
                text = page.extract_text() or ""

            # Apply financial text cleanup
            text = clean_extracted_text(text)

            # Detect footnotes in narrative text
            page_footnotes = detect_footnotes(text)
            page_data["footnotes"] = page_footnotes

            # Link footnotes to tables on same page
            if page_footnotes and page_data["tables"]:
                _link_footnotes_to_tables(page_data["tables"], page_footnotes)

            # Convert narrative text to markdown for better LLM comprehension
            text = text_to_markdown(text)

            page_data["text"] = text.strip()
            result["pages"].append(page_data)

    # Post-processing: detect borderless financial statement tables in text
    _detect_borderless_financial_tables(result)

    print(f"  Extracted {len(result['table_registry'])} tables from {len(result['pages'])} pages")
    return result


def _extract_cell_coordinates(found_table, page) -> list:
    """
    Extract cell-level bounding box coordinates from a pdfplumber table.
    Returns a 2D list matching table rows/cols with {"text", "bbox"} dicts.
    """
    try:
        cells = found_table.cells
        if not cells:
            return []

        table_data = found_table.extract()
        if not table_data:
            return []

        # pdfplumber cells is a flat list of (x0, y0, x1, y1) tuples
        # Map them to the 2D table structure
        n_rows = len(table_data)
        n_cols = len(table_data[0]) if table_data else 0

        coords = []
        cell_idx = 0
        for row_idx in range(n_rows):
            row_coords = []
            for col_idx in range(n_cols):
                if cell_idx < len(cells):
                    cell_bbox = list(cells[cell_idx])
                    cell_text = table_data[row_idx][col_idx] if col_idx < len(table_data[row_idx]) else ""
                    row_coords.append({
                        "text": clean_table_text(cell_text),
                        "bbox": cell_bbox,
                    })
                    cell_idx += 1
                else:
                    row_coords.append({"text": "", "bbox": None})
            coords.append(row_coords)
        return coords
    except Exception:
        return []


def _detect_headers(cleaned: list) -> tuple[list, list]:
    """
    Detect header rows in a financial table.
    Handles multi-row headers (common in SEC filings with year columns).
    """
    if not cleaned:
        return [], []

    if len(cleaned) == 1:
        return cleaned[0], []

    # Check if first two rows are both header-like
    # (e.g., row 1: "For the Years Ended December 31,", row 2: "2015 | 2014 | 2013")
    first_row = cleaned[0]
    second_row = cleaned[1] if len(cleaned) > 1 else []

    first_has_numbers = any(_is_numeric_cell(c) for c in first_row if c)
    second_has_numbers = any(_is_numeric_cell(c) for c in second_row if c)

    if not first_has_numbers and not second_has_numbers and len(cleaned) > 2:
        # Both rows are headers — merge them
        merged_headers = []
        for i in range(max(len(first_row), len(second_row))):
            h1 = first_row[i] if i < len(first_row) else ''
            h2 = second_row[i] if i < len(second_row) else ''
            if h1 and h2:
                merged_headers.append(f"{h1} {h2}".strip())
            else:
                merged_headers.append(h1 or h2)
        return merged_headers, cleaned[2:]

    return first_row, cleaned[1:]


def _is_numeric_cell(text: str) -> bool:
    """Check if a cell contains a numeric/financial value."""
    if not text:
        return False
    # Strip currency symbols, parentheses, spaces, commas
    cleaned = re.sub(r'[\$€£¥₹₩\s,\(\)\-%]', '', text)
    # Check if what remains is mostly digits
    if not cleaned:
        return False
    digit_ratio = sum(c.isdigit() for c in cleaned) / len(cleaned)
    return digit_ratio > 0.5


def _detect_table_scale(headers: list, rows: list, page, bbox) -> str:
    """
    Detect the number scale for a table (millions, thousands, billions).
    Checks table headers, caption above table, and first few cells.
    """
    # Check headers for scale indicators
    header_text = ' '.join(h for h in headers if h).lower()
    scale = _extract_scale_from_text(header_text)
    if scale:
        return scale

    # Check text just above the table (caption area)
    if bbox:
        try:
            x0, y0, x1, _y1 = bbox
            # Look 40 points above the table
            caption_area = page.within_bbox((x0 - 10, max(0, y0 - 40), x1 + 10, y0))
            if caption_area:
                caption_text = caption_area.extract_text() or ''
                scale = _extract_scale_from_text(caption_text.lower())
                if scale:
                    return scale
        except Exception:
            pass

    return None


def _extract_scale_from_text(text: str) -> str:
    """Extract number scale from text."""
    if re.search(r'in\s+millions|millions?\s+of\s+dollars|\$\s*in\s+millions', text):
        return 'millions'
    if re.search(r'in\s+thousands|thousands?\s+of\s+dollars|\$\s*in\s+thousands', text):
        return 'thousands'
    if re.search(r'in\s+billions|billions?\s+of\s+dollars|\$\s*in\s+billions', text):
        return 'billions'
    return None


def _link_footnotes_to_tables(tables: list, footnotes: list):
    """Link page-level footnotes to tables that reference them."""
    for table in tables:
        table_text = table.get('markdown', '')
        table_footnotes = []
        for fn in footnotes:
            marker = fn['marker']
            # Check if the table contains this footnote marker
            if marker in table_text:
                table_footnotes.append(fn)
        if table_footnotes:
            table['footnotes'] = table_footnotes


# ── Borderless Financial Statement Detection ──────────────────────────────────

# Patterns that identify a page as a financial statement
_FIN_STMT_HEADERS = [
    'consolidated statements of income',
    'consolidated statements of operations',
    'consolidated balance sheets',
    'consolidated statements of cash flows',
    'consolidated statements of comprehensive income',
    'consolidated statements of comprehensive loss',
    'consolidated statements of changes in',
    'consolidated statements of equity',
    'consolidated statements of stockholders',
    'consolidated statement of income',
    'consolidated statement of operations',
    'consolidated statement of cash flows',
]

# Pattern: line item label followed by dollar amounts (with $ optional)
# Matches: "Total Operating Revenues 131,620 127,079 120,550"
# Matches: "Net Income $ 18,375 $ 11,956 $ 23,547"
_FIN_LINE_ITEM_RE = re.compile(
    r'^([A-Za-z][A-Za-z\s,\(\)\-&/\']+?)\s+'
    r'[\$]?\s*[\(\-]?\s*[\d,]+\.?\d*\s*\)?\s*'
    r'(?:\[negative\]\s*)?'
    r'(?:[\$]?\s*[\(\-]?\s*[\d,]+\.?\d*\s*\)?)?',
    re.MULTILINE
)


def _detect_borderless_financial_tables(result: dict):
    """
    Post-process extraction results to detect borderless financial statements.
    
    SEC filings often have financial statements without visible table borders.
    pdfplumber misses these entirely. This function detects them by pattern
    matching on the text and creates virtual table entries.
    """
    for page_data in result["pages"]:
        # Skip pages that already have tables
        if page_data["tables"]:
            continue

        text = page_data["text"]
        if not text or len(text) < 100:
            continue

        # Check if page starts with a financial statement header
        first_200 = text[:200].lower()
        is_fin_stmt = any(header in first_200 for header in _FIN_STMT_HEADERS)
        if not is_fin_stmt:
            continue

        page_num = page_data["page_num"]

        # Parse the text into a structured table
        parsed = _parse_borderless_table(text)
        if not parsed:
            continue

        headers, rows, scale = parsed

        markdown = _table_to_markdown(headers, rows, scale)

        table_id = f"p{page_num}_t1_text"
        table_entry = {
            "table_id": table_id,
            "page_num": page_num,
            "markdown": markdown,
            "headers": headers,
            "rows": rows,
            "scale": scale,
            "source": "text_parsed",  # flag as text-derived
        }

        page_data["tables"].append(table_entry)
        result["table_registry"].append(table_entry)


def _parse_borderless_table(text: str) -> tuple:
    """
    Parse a borderless financial statement from text into structured data.
    
    Returns (headers, rows, scale) or None if parsing fails.
    """
    lines = text.strip().split('\n')
    if len(lines) < 5:
        return None

    # Detect scale
    scale = None
    from .financial_cleanup import _SCALE_PATTERNS
    for pattern in _SCALE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            scale_match = re.search(pattern, text, re.IGNORECASE)
            if 'million' in scale_match.group(0).lower():
                scale = 'millions'
            elif 'thousand' in scale_match.group(0).lower():
                scale = 'thousands'
            elif 'billion' in scale_match.group(0).lower():
                scale = 'billions'
            break

    # Find the year header line (e.g., "Years Ended December 31, 2015 2014 2013")
    year_columns = []
    header_line_idx = None
    for i, line in enumerate(lines[:10]):
        years = re.findall(r'\b(20\d{2}|19\d{2})\b', line)
        if len(years) >= 2:
            year_columns = years
            header_line_idx = i
            break

    if not year_columns:
        return None

    headers = ["Line Item"] + year_columns

    # Parse data lines after the header
    rows = []
    for line in lines[header_line_idx + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip metadata lines
        if stripped.lower().startswith('see notes') or stripped.lower().startswith('the accompanying'):
            continue

        # Try to extract line item name and numeric values
        row = _parse_financial_line(stripped, len(year_columns))
        if row:
            rows.append(row)

    if len(rows) < 3:
        return None

    return headers, rows, scale


def _parse_financial_line(line: str, expected_cols: int) -> list:
    """
    Parse a single financial statement line into [label, val1, val2, ...].
    
    Handles formats like:
    - "Total Operating Revenues 131,620 127,079 120,550"
    - "Net Income $ 18,375 $ 11,956 $ 23,547"
    - "Interest expense (4,920) (4,915) (2,667)"
    """
    # Remove [negative] annotations for parsing (we'll preserve in the value)
    clean_line = re.sub(r'\s*\[negative\]\s*', ' ', line)

    # Find all numeric values (including parenthetical negatives and $ prefixed)
    # Pattern matches: $123, (123), 123,456, 123.45, $(123), —
    number_pattern = r'[\$]?\s*\([\d,]+\.?\d*\)|[\$]?\s*[\-]?[\d,]+\.?\d*|—'
    numbers = re.findall(number_pattern, clean_line)

    if not numbers:
        return None

    # Clean numbers
    clean_numbers = []
    for n in numbers:
        n = n.strip().replace('$', '').strip()
        if n == '—':
            clean_numbers.append('—')
        elif '(' in n:
            # Parenthetical negative
            val = re.sub(r'[(),\s]', '', n)
            clean_numbers.append(f'({val})')
        else:
            clean_numbers.append(n.replace(' ', ''))

    if len(clean_numbers) < expected_cols:
        return None

    # Extract label: everything before the first number
    first_num_match = re.search(number_pattern, clean_line)
    if not first_num_match:
        return None

    label = clean_line[:first_num_match.start()].strip()
    # Clean up label
    label = re.sub(r'\s+', ' ', label).strip()
    if not label or len(label) < 2:
        return None

    # Take only the expected number of columns
    values = clean_numbers[:expected_cols]
    # Pad if needed
    while len(values) < expected_cols:
        values.append('')

    return [label] + values


def _table_to_markdown(headers: list, rows: list, scale: str = None) -> str:
    """Convert table headers and rows to markdown format with optional scale annotation."""
    if not headers:
        return ""

    lines = []
    # Scale annotation
    if scale:
        lines.append(f"[Scale: {scale}]")
    # Header row
    lines.append("| " + " | ".join(h or "" for h in headers) + " |")
    # Separator
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    # Data rows
    for row in rows:
        # Pad row if shorter than headers
        padded = row + [""] * (len(headers) - len(row))
        lines.append("| " + " | ".join(padded[:len(headers)]) + " |")

    return "\n".join(lines)


def _extract_text_outside_tables(page, table_bboxes: list) -> str:
    """Extract text from a page excluding areas covered by tables.
    Uses a margin buffer to avoid picking up table border text."""
    words = page.extract_words() or []

    # Filter out words that fall within table bounding boxes (with margin)
    margin = 2  # small margin to handle edge cases
    outside_words = []
    for word in words:
        in_table = False
        for bbox in table_bboxes:
            x0, y0, x1, y1 = bbox
            wx, wy = float(word['x0']), float(word['top'])
            if (x0 - margin) <= wx <= (x1 + margin) and (y0 - margin) <= wy <= (y1 + margin):
                in_table = True
                break
        if not in_table:
            outside_words.append(word)

    if not outside_words:
        return ""

    # Reconstruct text from words (group by line, detect paragraph breaks)
    lines = {}
    for word in outside_words:
        line_key = round(float(word['top']), 1)
        if line_key not in lines:
            lines[line_key] = []
        lines[line_key].append(word)

    text_lines = []
    prev_key = None
    for key in sorted(lines.keys()):
        line_words = sorted(lines[key], key=lambda w: float(w['x0']))

        # Detect gaps between words for proper spacing
        parts = []
        for i, w in enumerate(line_words):
            if i > 0:
                gap = float(w['x0']) - float(line_words[i-1]['x1'])
                if gap > 15:  # large gap suggests column separation
                    parts.append('  ')
            parts.append(w['text'])

        line_text = ' '.join(parts) if not any('  ' in p for p in parts) else ''.join(
            p if p == '  ' else f' {p}' for p in parts
        ).strip()
        text_lines.append(line_text)
        prev_key = key

    return "\n".join(text_lines)


def get_full_page_content(extraction_result: dict, page_num: int) -> str:
    """
    Get complete page content with tables rendered as markdown.
    This is what gets sent to the LLM — tables are structured, numbers are raw.
    """
    for page in extraction_result["pages"]:
        if page["page_num"] == page_num:
            parts = []
            if page["text"]:
                parts.append(page["text"])
            for table in page["tables"]:
                parts.append(f"\n[Table {table['table_id']}]\n{table['markdown']}\n")
            return "\n\n".join(parts)
    return ""


def get_pages_content(extraction_result: dict, page_nums: list[int]) -> str:
    """Get content for multiple pages with table structure preserved."""
    parts = []
    for p in sorted(page_nums):
        content = get_full_page_content(extraction_result, p)
        if content:
            parts.append(f"--- Page {p} ---\n{content}")
    return "\n\n".join(parts)


def search_tables(table_registry: list, query: str) -> list:
    """
    Search tables by keyword matching on headers, row labels, and cell content.
    Enhanced with financial synonym expansion, table type classification,
    temporal matching, and weighted scoring.
    Row labels (first column) get higher weight since financial tables use
    row headers for line items (Revenue, Capital Expenditures, etc.).
    Returns tables sorted by relevance.
    """
    from .financial_cleanup import FINANCIAL_SYNONYMS

    query_lower = query.lower()
    query_terms = set(query_lower.split())

    # Expand query with financial synonyms
    expanded_terms = set(query_terms)
    for canonical, synonyms in FINANCIAL_SYNONYMS.items():
        if canonical in query_lower or any(syn in query_lower for syn in synonyms):
            expanded_terms.add(canonical)
            expanded_terms.update(syn.split()[0] for syn in synonyms)  # add first word of each synonym
            # Also add full multi-word synonyms for phrase matching
            expanded_terms.update(synonyms)

    # Detect target table type from query
    target_table_type = _classify_query_table_type(query_lower)

    scored_tables = []

    for table in table_registry:
        score = 0
        # Match against headers (column headers like years, categories)
        header_text = " ".join(h.lower() for h in table.get("headers", []))
        for term in expanded_terms:
            if term in header_text:
                score += 5

        # Match against row labels (first column — line item names in financial tables)
        # This is critical for matching "capital expenditures", "revenue", etc.
        row_labels = []
        for row in table.get("rows", []):
            if row and row[0]:
                row_labels.append(str(row[0]).lower())
        row_label_text = " | ".join(row_labels)

        for term in expanded_terms:
            if term in row_label_text:
                score += 4  # Row label matches are high value (financial line items)

        # Match against all cell content
        for row in table.get("rows", []):
            row_text = " ".join(str(c).lower() for c in row)
            for term in expanded_terms:
                if term in row_text:
                    score += 1

        # Bonus for exact multi-word query match in headers or row labels
        if len(query_terms) > 1:
            query_phrase = query_lower
            if query_phrase in header_text or query_phrase in row_label_text:
                score += 15  # exact phrase match

        # Bonus for scale-annotated tables (more likely to contain financial data)
        if table.get("scale"):
            score += 2

        # Bonus if table has footnotes (indicates important financial table)
        if table.get("footnotes"):
            score += 1

        # Table type matching bonus — if query targets a specific statement type,
        # boost tables classified as that type
        if target_table_type and score > 0:
            table_type = _classify_table_type(table)
            if table_type == target_table_type:
                score += 8  # strong boost for matching statement type
            elif table_type and table_type != "unknown":
                score -= 1  # mild penalty for wrong statement type

        # Temporal matching — boost tables whose header columns contain years matching query
        query_years = re.findall(r'\b20\d{2}\b|\bfy\d{2,4}\b', query_lower)
        if query_years:
            for year in query_years:
                year_clean = year.replace('fy', '20') if year.startswith('fy') and len(year) == 4 else year
                if year in header_text or year_clean in header_text:
                    score += 3  # boost for year match in columns

        if score > 0:
            scored_tables.append((score, table))

    scored_tables.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in scored_tables]


def _classify_query_table_type(query_lower: str) -> str:
    """Classify what type of financial table a query is looking for."""
    income_terms = ['revenue', 'sales', 'income', 'earnings', 'profit', 'loss',
                    'expense', 'margin', 'ebitda', 'eps', 'operating', 'cost of']
    balance_terms = ['asset', 'liabilit', 'equity', 'debt', 'cash equivalent',
                     'receivable', 'payable', 'inventory', 'goodwill', 'working capital',
                     'current ratio', 'quick ratio', 'balance sheet']
    cashflow_terms = ['cash flow', 'cash provided', 'cash used', 'capex',
                      'capital expenditure', 'free cash flow', 'fcf', 'investing',
                      'financing activities', 'operating activities']
    segment_terms = ['segment', 'geographic', 'region', 'division', 'by product',
                     'by category', 'domestic', 'international']

    if any(t in query_lower for t in cashflow_terms):
        return "cashflow"
    elif any(t in query_lower for t in balance_terms):
        return "balance"
    elif any(t in query_lower for t in segment_terms):
        return "segment"
    elif any(t in query_lower for t in income_terms):
        return "income"
    return ""


def _classify_table_type(table: dict) -> str:
    """Classify a table as income/balance/cashflow/segment based on content."""
    headers = " ".join(h.lower() for h in table.get("headers", []))
    row_labels = []
    for row in table.get("rows", []):
        if row and row[0]:
            row_labels.append(str(row[0]).lower())
    label_text = " ".join(row_labels)
    all_text = headers + " " + label_text

    if any(t in all_text for t in ['total assets', 'total liabilities', 'stockholders equity',
                                    'balance sheet', 'current assets', 'current liabilities']):
        return "balance"
    elif any(t in all_text for t in ['net cash', 'cash flow', 'operating activities',
                                      'investing activities', 'financing activities',
                                      'capital expenditures']):
        return "cashflow"
    elif any(t in all_text for t in ['net revenue', 'total revenue', 'cost of',
                                      'gross profit', 'operating income', 'net income',
                                      'earnings per share', 'income from operations']):
        return "income"
    elif any(t in all_text for t in ['segment', 'geographic', 'americas', 'emea', 'apac']):
        return "segment"
    return "unknown"


def save_extraction(extraction_result: dict, output_path: str):
    """Save extraction results. Keeps table registry and page text for query use."""
    data = {
        "pages": [
            {
                "page_num": p["page_num"],
                "text": p["text"],
                "tables": [
                    {
                        "table_id": t["table_id"],
                        "markdown": t["markdown"],
                        "headers": t["headers"],
                        "rows": t.get("rows", []),
                        "scale": t.get("scale"),
                        "footnotes": t.get("footnotes", []),
                    }
                    for t in p["tables"]
                ],
                "footnotes": p.get("footnotes", []),
            }
            for p in extraction_result["pages"]
        ],
        "table_registry": [
            {
                "table_id": t["table_id"],
                "page_num": t["page_num"],
                "markdown": t["markdown"],
                "headers": t["headers"],
                "rows": t.get("rows", []),
                "scale": t.get("scale"),
                "footnotes": t.get("footnotes", []),
            }
            for t in extraction_result["table_registry"]
        ],
        "total_tables": len(extraction_result["table_registry"]),
        "total_pages": len(extraction_result["pages"]),
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_extraction(path: str) -> dict:
    """Load saved extraction results."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
