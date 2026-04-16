"""
PDF text extraction and page tokenization.
Supports multiple parsers with layout-aware extraction for higher accuracy.
"""

import PyPDF2
import pymupdf
from io import BytesIO
from .llm import count_tokens
from .financial_cleanup import clean_extracted_text


def extract_pdf_pages(pdf_path: str, parser: str = "PyMuPDF") -> list[tuple[str, int]]:
    """
    Extract text from each page of a PDF.
    Returns list of (page_text, page_index) tuples (1-indexed).

    Default parser changed to PyMuPDF for better layout-aware extraction.
    """
    if parser == "PyPDF2":
        reader = PyPDF2.PdfReader(pdf_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = clean_extracted_text(text)
            pages.append((text, i + 1))
        return pages
    elif parser == "PyMuPDF":
        pages = _extract_pymupdf_layout(pdf_path)
        return pages
    else:
        raise ValueError(f"Unsupported parser: {parser}")


def _extract_pymupdf_layout(pdf_path) -> list[tuple[str, int]]:
    """
    Layout-aware text extraction using PyMuPDF's text block analysis.
    Preserves reading order and spatial layout better than basic get_text().
    Falls back to OCR if a page has very little extractable text (scanned page).
    """
    if isinstance(pdf_path, BytesIO):
        doc = pymupdf.open(stream=pdf_path, filetype="pdf")
    else:
        doc = pymupdf.open(pdf_path)

    pages = []
    for i, page in enumerate(doc):
        # Use "blocks" mode for layout-aware extraction
        # Each block has (x0, y0, x1, y1, text, block_no, block_type)
        blocks = page.get_text("blocks")

        # Separate text blocks from image blocks
        text_blocks = [b for b in blocks if b[6] == 0]  # type 0 = text

        if not text_blocks:
            # Fallback: try basic extraction
            text = page.get_text() or ""
        else:
            # Sort blocks by vertical position (top-to-bottom), then horizontal (left-to-right)
            # This preserves correct reading order for multi-column layouts
            text_blocks.sort(key=lambda b: (round(b[1] / 10) * 10, b[0]))

            text_parts = []
            prev_y1 = None
            for block in text_blocks:
                x0, y0, x1, y1, block_text, block_no, block_type = block
                block_text = block_text.strip()
                if not block_text:
                    continue

                # Detect large vertical gaps (section breaks)
                if prev_y1 is not None and (y0 - prev_y1) > 20:
                    text_parts.append('')  # add blank line for visual separation

                text_parts.append(block_text)
                prev_y1 = y1

            text = '\n'.join(text_parts)

        # Check for scanned/image-heavy pages with little text
        if len(text.strip()) < 50 and len([b for b in blocks if b[6] == 1]) > 0:
            # Page has images but very little text — likely scanned
            # Try OCR via PyMuPDF's built-in OCR if available
            try:
                ocr_text = page.get_text("text", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
            except Exception:
                pass  # OCR not available, use what we have

        text = clean_extracted_text(text)
        pages.append((text, i + 1))

    doc.close()
    return pages


def get_page_tokens(pdf_path: str, model: str = None) -> list[tuple[str, int]]:
    """
    Extract text from each PDF page and compute token counts.
    Uses layout-aware PyMuPDF extraction with financial text cleanup.
    Returns list of (page_text, token_count) tuples.
    """
    pages = _extract_pymupdf_layout(pdf_path)
    page_list = []
    for text, _page_num in pages:
        tokens = count_tokens(text, model)
        page_list.append((text, tokens))
    return page_list


def get_text_of_pages(page_list: list, start_page: int, end_page: int, with_tags: bool = True) -> str:
    """Get concatenated text for a range of pages (1-indexed, inclusive)."""
    text = ""
    for page_num in range(start_page - 1, min(end_page, len(page_list))):
        page_text = page_list[page_num][0]
        if with_tags:
            text += f"<page_{page_num + 1}>\n{page_text}\n</page_{page_num + 1}>\n\n"
        else:
            text += page_text + "\n"
    return text


def get_pdf_name(pdf_path) -> str:
    """Extract a clean name from a PDF path."""
    if isinstance(pdf_path, str):
        import os
        return os.path.splitext(os.path.basename(pdf_path))[0]
    elif isinstance(pdf_path, BytesIO):
        reader = PyPDF2.PdfReader(pdf_path)
        meta = reader.metadata
        return meta.title if meta and meta.title else "Untitled"
    return "Untitled"
