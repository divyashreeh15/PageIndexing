# PageIndexing: Structure-First Financial Document RAG

A four-channel RAG (Retrieval-Augmented Generation) system for financial document analysis, developed as an M.Tech thesis project at RV College of Engineering. Inspired by [VectifyAI's PageIndex](https://github.com/VectifyAI/PageIndex).

**Evaluated on [FinanceBench](https://github.com/patronus-ai/financebench) (150 questions, 90 documents):**

| Metric | 3-channel (150Q) | 4-ch + MiniLM (150Q) | **4-ch + bge-small (55Q)** |
|--------|-----------------|----------------------|----------------------------|
| Answer Accuracy (LLM-judge) | 70.7% (106/150) | 67.3% (101/150) | 67.3% (101/150) |
| Hit@5 | 74.7% | 75.3% | **78.2%** |
| Recall@5 | 69.6% | 70.2% | **76.7%** |
| MRR@5 | 47.7% | 48.2% | **67.7%** |
| Avg latency | 14.2s | 31.0s | 43.3s |

> **Key result:** The 4-channel system with `BAAI/bge-small-en-v1.5` dense encoder + notes-page detection + YoY/trend query routing + 9 financial synonym groups + optimized fusion weights achieves **+20% MRR@5** and **+7.1% Recall@5** over the 3-channel baseline, demonstrating that lightweight dense retrieval combined with domain-specific heuristics significantly outperforms both previous configurations.

## How It Works

```
PDF Document
     │
     ▼
┌──────────────────────────┐
│  1. Table & Text         │  pdfplumber extracts tables with structure
│     Extraction           │  + narrative text per page (no flattening)
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  2. BM25 Keyword Index   │  Financial-domain tokenizer: preserves
│                          │  dollar amounts, dates, tickers, bigrams,
│                          │  synonyms (revenue/sales/turnover)
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  3. Heuristic Tree       │  Regex-based hierarchical structure for
│     Builder              │  SEC filings (PART/Item/Note headings)
│                          │  Instant — zero LLM calls at index time
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  4. Dense Embedding      │  BAAI/bge-small-en-v1.5
│     Index (FAISS)        │  384-dim vectors, IndexFlatIP (cosine)
│                          │  Semantic fallback for paraphrase queries
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  5. Four-Channel Query   │  Fused retrieval:
│                          │    ① BM25 keyword search
│                          │    ② Structure tree navigation (LLM)
│                          │    ③ Table header/content lookup
│                          │    ④ Dense semantic search (FAISS)
│                          │  → Score fusion → Cross-encoder rerank
│                          │  → LLM answer with confidence + citations
└──────────────────────────┘
```

### Design Rationale

The primary channels (BM25 + structured tables + heuristic tree) handle the majority of financial queries well because:
- Dollar amounts, percentages, and ticker symbols require **exact matching** — BM25 finds `$131,620` directly
- Tables store row/column relationships that prose embeddings lose
- SEC 10-K filings have **predictable structure** (PART I / Item 1 / Note 11) that regex reliably captures

The dense FAISS channel (Channel 4) acts as a **semantic fallback** for queries that use paraphrasing, analyst-style language ("how did margins trend"), or terminology the BM25 vocabulary misses. BM25 + Dense agreement triggers a fusion bonus, raising confidence when both independent signals converge on the same page.

**Current limitations:**
- Single-document queries only (no cross-document reasoning)
- No multi-hop inference across tables on separate pages
- Vision/chart understanding is experimental (image captions only)
- Re-indexing required when a document changes

## Quick Start

### 1. Install Dependencies

```bash
cd PageIndexing
pip install -r pageindexing/requirements.txt
```

**Core requirements:** `litellm`, `pdfplumber`, `pymupdf`, `sentence-transformers`, `faiss-cpu`, `python-dotenv`, `pyyaml`

### 2. Set Up API Keys

Create a `.env` file:

```bash
# Required: LLM provider (Cerebras is fastest for this workload)
CEREBRAS_API_KEY=your-key-here       # https://inference.cerebras.ai/

# Optional but recommended: suppresses HuggingFace rate-limit warnings
HF_TOKEN=hf_your_token_here          # https://huggingface.co/settings/tokens

# Optional: MongoDB for persistent caching (falls back to results/ JSON if unavailable)
MONGO_URI=mongodb://localhost:27017
```

### 3. Build a Document Index (CLI)

```bash
# Index a PDF — builds BM25 + tree + tables + FAISS dense index (4 steps)
python run.py index --pdf_path documents/pdfs/VERIZON_2015_10K.pdf

# Show the detected section tree
python run.py index --pdf_path documents/pdfs/VERIZON_2015_10K.pdf --show-tree

# Use LLM-based tree builder instead of heuristic (slower, uses API tokens)
python run.py index --pdf_path documents/report.pdf --llm-tree
```

Output files in `results/`:
```
VERIZON_2015_10K_structure.json   # Hierarchical section tree
VERIZON_2015_10K_tables.json      # Extracted tables
VERIZON_2015_10K_bm25.json        # BM25 keyword index
VERIZON_2015_10K_dense.json       # FAISS metadata
VERIZON_2015_10K_dense.faiss      # FAISS binary index
```

### 4. Query the Document (CLI)

```bash
# Single question (all 4 channels + cross-encoder reranking)
python run.py query \
  --tree_path results/VERIZON_2015_10K_structure.json \
  --pdf_path documents/pdfs/VERIZON_2015_10K.pdf \
  --question "What was the total operating revenue in 2015?"

# Interactive mode (loop)
python run.py query \
  --tree_path results/VERIZON_2015_10K_structure.json \
  --pdf_path documents/pdfs/VERIZON_2015_10K.pdf
```

### 5. Run the Web Application

```bash
# FastAPI server with document upload, query UI, and trace explorer
python -m uvicorn web.server:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) — the web UI provides:
- **Query page**: Ask questions against indexed documents
- **Trace page**: Full evidence trail showing which pages, tables, and tree sections contributed to each answer
- **PDF upload**: Upload new PDFs, auto-indexed and cached in MongoDB
- **PDF highlighting**: Source pages rendered with answer terms highlighted

### 6. Streamlit Dashboard (Alternative UI)

```bash
streamlit run app.py
```

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Four-Channel Fusion                          │
│                                                                  │
│  ┌──────────┐  ┌────────────────┐  ┌──────────┐  ┌──────────┐  │
│  │  BM25    │  │  Structure     │  │  Table   │  │  Dense   │  │
│  │ Keyword  │  │  Tree          │  │  Lookup  │  │  FAISS   │  │
│  │  Search  │  │  Navigation    │  │          │  │ (384-dim)│  │
│  │          │  │  (LLM-driven)  │  │          │  │  cosine  │  │
│  └────┬─────┘  └───────┬────────┘  └────┬─────┘  └────┬─────┘  │
│       │                │                │              │        │
│       └────────────────┴────────────────┴──────────────┘        │
│                                 ▼                                │
│                        Score Fusion                              │
│               (rank-decay + overlap bonuses)                     │
│                                 │                                │
│                                 ▼                                │
│                  Cross-Encoder Reranking                         │
│               (ms-marco-MiniLM-L-6-v2)                          │
│                                 │                                │
│                                 ▼                                │
│                    LLM Answer Generation                         │
│               (confidence + key figures + citations)             │
└──────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
PageIndexing/
├── run.py                          # CLI entry point (index, query)
├── app.py                          # Streamlit dashboard UI
├── config.yaml                     # Model & tree-building settings
├── example_pipeline.py             # End-to-end demo script
├── test_extraction.py              # Extraction test script
│
├── pageindexing/                   # Core library
│   ├── pdf_parser.py               # PDF text extraction (PyPDF2)
│   ├── table_extractor.py          # Table-aware extraction (pdfplumber)
│   ├── financial_cleanup.py        # Financial-domain text cleanup
│   ├── heuristic_tree.py           # Regex-based tree builder (instant, no LLM)
│   ├── tree_builder.py             # LLM-based tree builder (optional)
│   ├── bm25_index.py               # BM25 keyword index with financial bigrams
│   ├── dense_index.py              # FAISS dense index (BAAI/bge-small-en-v1.5)
│   ├── retriever.py                # Four-channel fusion retriever
│   ├── llm.py                      # LLM abstraction (LiteLLM)
│   ├── summarizer.py               # Section summarization
│   ├── store.py                    # MongoDB persistence layer
│   ├── utils.py                    # Config, JSON parsing, tree helpers
│   └── requirements.txt            # Python dependencies
│
├── web/                            # FastAPI web application
│   ├── server.py                   # FastAPI routes + document management
│   ├── templates/
│   │   ├── query.html              # Query interface
│   │   └── trace.html              # Trace & tree explorer
│   └── static/
│       ├── css/style.css
│       └── js/app.js
│
├── documents/                      # Input PDFs
├── results/                        # Generated indexes (JSON + .faiss binaries)
├── logs/                           # Processing logs (JSON)
└── College_Documentation/          # Project documentation (chapters)
```

## Database

MongoDB is used for persistent caching of indexed documents:

| Setting | Value |
|---------|-------|
| **Database** | `FinanceTreeDB` |
| **Collection** | `TreeCollections` |
| **URI** | `mongodb://localhost:27017` (configurable via `MONGO_URI` env var) |

Each document stores: tree structure, table extractions, BM25 index data, page/table/term counts, and timestamps. Documents are auto-loaded from MongoDB on server startup; if MongoDB is unavailable, the app falls back to reading from `results/` JSON files. The FAISS `.faiss` binary files are always read from disk, not stored in MongoDB.

## Supported LLM Providers

Uses [LiteLLM](https://docs.litellm.ai/docs/providers) for multi-provider support:

| Provider | Model | Config key |
|----------|-------|------------|
| **Cerebras** (recommended) | Qwen 3 235B | `cerebras/qwen-3-235b-a22b-instruct-2507` |
| Cerebras | Llama 3.1 8B | `cerebras/llama3.1-8b` |
| Google | Gemini 2.5 Flash | `gemini/gemini-2.5-flash` |
| Groq | Llama 3.3 70B | `groq/llama-3.3-70b-versatile` |
| Groq | Llama 3.1 8B | `groq/llama-3.1-8b-instant` |
| OpenAI | GPT-4o | `gpt-4o` |
| Anthropic | Claude Sonnet | `anthropic/claude-sonnet-4-6` |

Change the model in `config.yaml` or via `--model` flag.

## Configuration

Edit `config.yaml`:

```yaml
model: "cerebras/qwen-3-235b-a22b-instruct-2507"
toc_check_page_num: 20          # Pages to scan for table of contents
max_page_num_each_node: 10      # Max pages per tree node
max_token_num_each_node: 20000  # Max tokens per node
if_add_node_id: "yes"
if_add_node_summary: "yes"
if_add_doc_description: "yes"
if_add_node_text: "no"          # Set to "yes" to include raw text
```

## Tested Documents

| Document | Pages | Tables | BM25 Terms | Dense Vectors |
|----------|-------|--------|------------|---------------|
| Verizon 2015 10-K | 127 | 29 | 31,196 | 127 |
| Salesforce 2023 10-K | 152 | — | 35,212 | 152 |
| + 88 FinanceBench docs | varies | varies | varies | varies |

## Credits

Inspired by [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) — a structure-first, reasoning-based RAG framework for financial documents.

FinanceBench benchmark by [Patronus AI](https://github.com/patronus-ai/financebench).