---
name: financial-rag
description: "Build and maintain a vectorless RAG system for financial documents (annual reports, 10-Ks). Use when: adding documents, querying financial data, debugging retrieval accuracy, modifying table extraction, or extending the pipeline. Covers table-preserving PDF extraction, structural tree indexing, BM25 keyword search, and LLM reasoning-based retrieval."
argument-hint: "Describe what you want to do with the financial RAG system"
---

# Financial Document RAG — Vectorless, Structure-Preserving

## Architecture Overview

This system retrieves information from financial documents **without vector embeddings**.
Numbers stay as raw authoritative text. Tables keep their row/column structure.

```
PDF Document
     │
     ▼
┌──────────────────────────┐
│  Layer 1: EXTRACTION     │
│  ├─ pdfplumber tables    │  → Tables extracted as structured markdown
│  ├─ PyPDF2 text          │  → Narrative text per page (raw, no embeddings)
│  └─ Page metadata        │  → Page numbers, bounding boxes preserved
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  Layer 2: INDEXING        │
│  ├─ Tree Structure Index │  → LLM builds hierarchical TOC (sections/subsections)
│  ├─ Table Registry       │  → Tables stored with page, section, column headers
│  └─ BM25 Keyword Index   │  → Exact-match search for terms, figures, tickers
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  Layer 3: RETRIEVAL       │
│  ├─ Structure Navigation │  → LLM reasons over tree to find relevant sections
│  ├─ BM25 Term Lookup     │  → Finds exact numbers, tickers, financial terms
│  ├─ Table Lookup         │  → Retrieves full tables by section/keyword
│  └─ Fusion               │  → Merges results, ranks by relevance
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  Layer 4: GENERATION      │
│  LLM receives:            │
│  ├─ Raw page text         │  → Numbers exactly as printed in the report
│  ├─ Structured tables     │  → Full markdown tables with headers + rows
│  └─ Section context       │  → Which section/page each piece came from
└──────────────────────────┘
```

## Why No Vector Embeddings?

1. **Numbers lose meaning in embedding space**: "Revenue: $94.4B" and "Revenue: $12.1B" 
   have nearly identical embeddings but completely different meanings
2. **Tables lose structure**: Embeddings flatten row/column relationships — you can't 
   tell which number belongs to which row header
3. **Financial terms need exact match**: "EBITDA", "FY2024", "10-K" need keyword 
   precision, not semantic similarity

## Key Design Decisions

- **pdfplumber for tables**: Only library that preserves cell boundaries reliably
- **BM25 for keyword search**: Catches exact financial terms, dollar amounts, dates
- **LLM tree navigation for context**: Understands document structure like a human analyst
- **Raw text always passed to LLM**: Numbers are never transformed — they go from PDF to LLM as-is

## File Structure

```
pageindexing/
├── pdf_parser.py        # PDF text extraction (per-page)
├── table_extractor.py   # Table-aware extraction with pdfplumber
├── heuristic_tree.py    # Regex-based tree builder for 10-K filings (instant, no LLM)
├── tree_builder.py      # LLM-based tree builder (slower, needs API calls)
├── bm25_index.py        # BM25 keyword index for exact term matching
├── retriever.py         # Fusion retriever: structure + BM25 + tables
├── summarizer.py        # Section summarization
├── llm.py               # LLM abstraction (Groq/LiteLLM)
└── utils.py             # Config, JSON parsing, tree helpers
```

## Commands

```bash
# Index a document (heuristic tree — instant, zero LLM calls)
python run.py index --pdf_path report.pdf

# Index with LLM-based tree builder (slower, better for non-10-K docs)
python run.py index --pdf_path report.pdf --llm-tree

# Query (loads saved indexes for fast startup)
python run.py query --tree_path results/report_structure.json --pdf_path report.pdf \
  --question "What was total revenue in 2015?"

# Interactive Q&A
python run.py query --tree_path results/report_structure.json --pdf_path report.pdf
```

## When Working on This System

- **Adding a new document**: Run `python run.py index --pdf_path <file>` — builds tree + BM25 + table registry instantly
- **Non-10-K documents**: Use `--llm-tree` flag to let the LLM detect sections (slower, needs Groq API)
- **Low retrieval accuracy**: Check if tables are being extracted correctly (`table_extractor.py`), verify BM25 is finding the right terms
- **Rate limits with Groq**: Increase `GROQ_REQUEST_DELAY` env var (default 8s between calls)
- **Missing financial figures**: Usually a BM25 issue — check that the term exists in the extracted text
- **Wrong section retrieved**: Usually a tree structure issue — check the generated `_structure.json`
- **LLM returns wrong answer but right pages**: 8B model limitation — consider using a larger model for answer generation
