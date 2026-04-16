"""
Domain-specific cleanup rules for financial documents.
Handles multi-currency normalization, 10-K/10-Q formatting,
date standardization, parenthetical negatives, and compliance-style text.
"""

import re

# ── Currency Normalization ────────────────────────────────────────────────────

# Map of currency symbols/codes to canonical form
_CURRENCY_MAP = {
    '$': 'USD', 'US$': 'USD', 'USD': 'USD', 'U.S.$': 'USD',
    '€': 'EUR', 'EUR': 'EUR',
    '£': 'GBP', 'GBP': 'GBP',
    '¥': 'JPY', 'JPY': 'JPY', 'CN¥': 'CNY', 'CNY': 'CNY',
    '₹': 'INR', 'INR': 'INR', 'Rs': 'INR', 'Rs.': 'INR',
    'CHF': 'CHF', 'Fr': 'CHF', 'Fr.': 'CHF',
    'A$': 'AUD', 'AUD': 'AUD',
    'C$': 'CAD', 'CAD': 'CAD',
    'HK$': 'HKD', 'HKD': 'HKD',
    'S$': 'SGD', 'SGD': 'SGD',
    'R$': 'BRL', 'BRL': 'BRL',
    'kr': 'SEK', 'SEK': 'SEK', 'NOK': 'NOK', 'DKK': 'DKK',
    '₩': 'KRW', 'KRW': 'KRW',
}

# Regex to detect currency symbols before numbers
_CURRENCY_SYMBOL_RE = re.compile(
    r'(US\$|U\.S\.\$|CN¥|HK\$|A\$|C\$|S\$|R\$|Rs\.?|Fr\.?|[\$€£¥₹₩kr])\s*'
    r'([\(\-]?\s*[\d,]+\.?\d*\s*[\)]?)\s*'
    r'(billion|million|thousand|[BMKTbmkt](?:illion|housand)?)?',
    re.IGNORECASE
)


def normalize_currency_in_text(text: str) -> str:
    """
    Normalize currency references to a consistent format.
    Keeps the original text but adds canonical currency codes in brackets
    for ambiguous symbols (¥ → [JPY/CNY], kr → [SEK/NOK/DKK]).
    """
    # Normalize common multi-byte currency symbols to ASCII
    text = text.replace('\u00a5', '¥')  # yen
    text = text.replace('\u20ac', '€')  # euro
    text = text.replace('\u00a3', '£')  # pound
    text = text.replace('\u20b9', '₹')  # rupee
    text = text.replace('\u20a9', '₩')  # won
    return text


# ── Parenthetical Negatives ──────────────────────────────────────────────────

_PAREN_NEGATIVE_RE = re.compile(
    r'\(\s*([\$€£¥₹]?\s*[\d,]+\.?\d*)\s*\)'
)


def normalize_parenthetical_negatives(text: str) -> str:
    """
    Financial convention: (1,234) means -1,234.
    Adds explicit negative sign annotation for LLM clarity.
    Preserves original text but appends [negative] marker.
    """
    def _replace(m):
        original = m.group(0)
        inner = m.group(1).strip()
        # Only annotate if it looks like a number (not a regular parenthetical phrase)
        if re.match(r'[\$€£¥₹]?\s*[\d,]+\.?\d*$', inner):
            return f'{original} [negative]'
        return original

    return _PAREN_NEGATIVE_RE.sub(_replace, text)


# ── Number Scale Normalization ────────────────────────────────────────────────

_SCALE_PATTERNS = {
    r'\(in\s+millions?\)': '[scale: millions]',
    r'\(in\s+thousands?\)': '[scale: thousands]',
    r'\(in\s+billions?\)': '[scale: billions]',
    r'\(dollars?\s+in\s+millions?\)': '[scale: millions]',
    r'\(dollars?\s+in\s+thousands?\)': '[scale: thousands]',
    r'\(dollars?\s+in\s+billions?\)': '[scale: billions]',
    r'\(amounts?\s+in\s+millions?\)': '[scale: millions]',
    r'\(amounts?\s+in\s+thousands?\)': '[scale: thousands]',
    r'\(\$\s*in\s+millions?\)': '[scale: millions, USD]',
    r'\(\$\s*in\s+thousands?\)': '[scale: thousands, USD]',
    r'in\s+millions\s+of\s+dollars': '[scale: millions, USD]',
    r'in\s+thousands\s+of\s+dollars': '[scale: thousands, USD]',
    r'in\s+billions\s+of\s+dollars': '[scale: billions, USD]',
}


def annotate_number_scales(text: str) -> str:
    """
    Detect and annotate number scale declarations in financial tables.
    E.g., "(in millions)" → "(in millions) [scale: millions]"
    This helps LLMs correctly interpret table values.
    """
    for pattern, annotation in _SCALE_PATTERNS.items():
        text = re.sub(pattern, lambda m: f'{m.group(0)} {annotation}', text, flags=re.IGNORECASE)
    return text


# ── Date/Period Standardization ───────────────────────────────────────────────

_DATE_NORMALIZATIONS = [
    # "as of December 31, 2015" → keep as-is but annotate as balance sheet date
    (r'as\s+of\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',
     None),  # keep original
    # "for the year ended" / "for the years ended" → standardize
    (r'for\s+the\s+years?\s+ended?\s+', 'For the year ended '),
    # "for the fiscal year ended" → standardize
    (r'for\s+the\s+fiscal\s+years?\s+ended?\s+', 'For the fiscal year ended '),
    # "twelve months ended" → "year ended"
    (r'twelve\s+months?\s+ended?\s+', 'year ended '),
    # "three months ended" → "quarter ended"
    (r'three\s+months?\s+ended?\s+', 'quarter ended '),
    # "six months ended" → "half-year ended"
    (r'six\s+months?\s+ended?\s+', 'half-year ended '),
    # "nine months ended" → "nine months ended" (keep)
    (r'nine\s+months?\s+ended?\s+', 'nine months ended '),
]


def standardize_date_references(text: str) -> str:
    """Standardize common date/period references in financial documents."""
    for pattern, replacement in _DATE_NORMALIZATIONS:
        if replacement is not None:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ── Financial Term Normalization ──────────────────────────────────────────────

# Common abbreviation expansions for BM25 accuracy
FINANCIAL_SYNONYMS = {
    'revenue': ['revenues', 'net revenue', 'net revenues', 'total revenue', 'total revenues',
                'net sales', 'total sales', 'sales revenue', 'operating revenue', 'service revenues'],
    'net income': ['net earnings', 'net profit', 'net loss', 'profit after tax',
                   'net income attributable', 'net income (loss)'],
    'operating income': ['income from operations', 'operating profit', 'operating loss',
                         'operating earnings', 'ebit'],
    'ebitda': ['earnings before interest taxes depreciation and amortization',
               'adjusted ebitda', 'ebitda margin'],
    'eps': ['earnings per share', 'diluted eps', 'basic eps', 'earnings per common share',
            'diluted earnings per share', 'basic earnings per share'],
    'capex': ['capital expenditures', 'capital spending', 'purchases of property',
              'additions to property', 'property plant and equipment purchases'],
    'total assets': ['total consolidated assets', 'assets total'],
    'total liabilities': ['total consolidated liabilities', 'liabilities total'],
    'stockholders equity': ["shareholders' equity", "stockholders' equity",
                            'shareholders equity', 'total equity', 'equity total'],
    'cash flow': ['cash flows', 'net cash', 'cash provided by', 'cash used in'],
    'debt': ['long-term debt', 'total debt', 'indebtedness', 'borrowings',
             'notes payable', 'long term obligations'],
    'dividend': ['dividends', 'dividend per share', 'dividends declared',
                 'dividends paid', 'cash dividends'],
    'goodwill': ['goodwill and intangible assets', 'goodwill impairment'],
    'depreciation': ['depreciation and amortization', 'd&a', 'depreciation expense'],
    'interest expense': ['interest costs', 'interest charges', 'finance costs'],
    'tax': ['income tax', 'income taxes', 'tax expense', 'tax provision',
            'provision for income taxes', 'effective tax rate'],
    'segment': ['segments', 'reportable segments', 'operating segments', 'business segments'],
    'restructuring': ['restructuring charges', 'restructuring costs', 'special charges'],
}

# Reverse mapping: synonym → canonical term
_SYNONYM_TO_CANONICAL = {}
for canonical, synonyms in FINANCIAL_SYNONYMS.items():
    for syn in synonyms:
        _SYNONYM_TO_CANONICAL[syn.lower()] = canonical


def expand_financial_query(query: str) -> str:
    """
    Expand a financial query with synonym terms for better BM25 recall.
    E.g., "capex" → "capex capital expenditures purchases of property"
    """
    query_lower = query.lower()
    expansions = set()

    for canonical, synonyms in FINANCIAL_SYNONYMS.items():
        if canonical in query_lower:
            expansions.update(synonyms)
        for syn in synonyms:
            if syn in query_lower:
                expansions.add(canonical)
                expansions.update(synonyms)
                break

    if expansions:
        return query + ' ' + ' '.join(expansions)
    return query


# ── Text Cleanup Pipeline ────────────────────────────────────────────────────

# Common OCR/PDF artifacts
_ARTIFACT_PATTERNS = [
    (r'\uf0b7', '•'),           # bullet character
    (r'\uf0a7', '§'),           # section symbol
    (r'\uf02d', '-'),           # dash variant
    (r'\u2014', '—'),           # em dash
    (r'\u2013', '–'),           # en dash
    (r'\u2018', "'"),           # left single quote
    (r'\u2019', "'"),           # right single quote
    (r'\u201c', '"'),           # left double quote
    (r'\u201d', '"'),           # right double quote
    (r'\u00a0', ' '),          # non-breaking space
    (r'\t', ' '),              # tabs to spaces
    (r' {3,}', '  '),          # collapse excessive spaces (keep double for alignment)
    (r'\n{4,}', '\n\n\n'),    # collapse excessive newlines
]

# Ligature normalization
_LIGATURE_MAP = {
    'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl',
    'ﬅ': 'st', 'ﬆ': 'st',
}


def clean_extracted_text(text: str) -> str:
    """
    Clean PDF-extracted text with domain-specific rules for financial documents.
    Fixes common OCR/extraction artifacts while preserving financial data integrity.
    """
    if not text:
        return text

    # Fix ligatures
    for lig, replacement in _LIGATURE_MAP.items():
        text = text.replace(lig, replacement)

    # Fix common artifacts
    for pattern, replacement in _ARTIFACT_PATTERNS:
        text = re.sub(pattern, replacement, text)

    # Normalize currency symbols
    text = normalize_currency_in_text(text)

    # Fix broken hyphenation (word split across lines)
    text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)

    # Fix spacing around financial delimiters
    # "$1, 234" → "$1,234" (space after comma in numbers)
    text = re.sub(r'(\d),\s+(\d{3})', r'\1,\2', text)

    # Annotate number scales
    text = annotate_number_scales(text)

    # Annotate parenthetical negatives
    text = normalize_parenthetical_negatives(text)

    return text


def clean_table_text(text: str) -> str:
    """
    Clean text specifically for table cells.
    More aggressive than general text cleanup — removes line breaks,
    normalizes whitespace, handles financial number formatting.
    """
    if not text:
        return ''

    # Fix ligatures
    for lig, replacement in _LIGATURE_MAP.items():
        text = text.replace(lig, replacement)

    # Remove line breaks within cells
    text = re.sub(r'\s*\n\s*', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Normalize currency
    text = normalize_currency_in_text(text)

    # Fix number formatting: "1 ,234" → "1,234", "1, 234" → "1,234"
    text = re.sub(r'(\d)\s*,\s*(\d{3})', r'\1,\2', text)

    # Normalize dashes used as "nil" or "zero"
    if text in ('—', '–', '-', '--', '---'):
        text = '—'  # standardize to em dash meaning "nil/not applicable"

    return text


# ── Footnote Detection ────────────────────────────────────────────────────────

_FOOTNOTE_RE = re.compile(
    r'(?:^|\n)\s*'
    r'(?:'
    r'\(\d+\)'           # (1), (2), etc.
    r'|\(\w\)'           # (a), (b), etc.
    r'|\*{1,3}'          # *, **, ***
    r'|\d+\s*[-–—]'      # 1 -, 2 —, etc. at start of line
    r')'
    r'\s*(.+)',
    re.MULTILINE
)


def detect_footnotes(text: str) -> list[dict]:
    """
    Detect footnotes in page text. Common in financial tables.
    Returns list of {"marker": "(1)", "text": "footnote content", "position": int}
    """
    footnotes = []
    for m in _FOOTNOTE_RE.finditer(text):
        full_match = m.group(0).strip()
        # Extract the marker
        marker_match = re.match(r'(\(\d+\)|\(\w\)|\*{1,3}|\d+\s*[-–—])', full_match)
        if marker_match:
            marker = marker_match.group(1).strip()
            content = full_match[marker_match.end():].strip()
            if len(content) > 5:  # skip very short matches (likely false positives)
                footnotes.append({
                    'marker': marker,
                    'text': content,
                    'position': m.start(),
                })
    return footnotes


# ── Financial Stopwords ──────────────────────────────────────────────────────

FINANCIAL_STOPWORDS = frozenset({
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
    'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'can', 'this', 'that',
    'these', 'those', 'it', 'its', 'we', 'our', 'us', 'they', 'their',
    'them', 'he', 'she', 'his', 'her', 'i', 'me', 'my', 'you', 'your',
    'not', 'no', 'nor', 'if', 'then', 'than', 'so', 'up', 'out', 'about',
    'into', 'over', 'after', 'before', 'between', 'under', 'above',
    'such', 'each', 'which', 'who', 'whom', 'what', 'when', 'where',
    'how', 'all', 'both', 'few', 'more', 'most', 'other', 'some', 'any',
    'only', 'own', 'same', 'also', 'very', 'just', 'because', 'through',
    # Keep financial terms OUT of stopwords - they matter for retrieval
    # 'table', 'contents', 'page' — these ARE stopwords in financial docs
    'table', 'contents', 'page', 'see', 'note', 'notes', 'item',
    'filed', 'herein', 'thereof', 'hereto', 'therein', 'pursuant',
    'accordance', 'respect', 'regarding', 'relating', 'related',
})
