# PageIndexing: Vectorless Financial Document RAG

A reasoning-based RAG (Retrieval-Augmented Generation) system for financial document analysis — inspired by [VectifyAI's PageIndex](https://github.com/VectifyAI/PageIndex) which achieved **98.7% accuracy** on FinanceBench.

**No vector database. No chunking. No embeddings.** Three-channel fusion retrieval with LLM reasoning over raw document structure.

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
│  2. BM25 Keyword Index   │  Exact-match index for financial terms,
│                          │  dollar amounts, dates, tickers, bigrams
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  3. Heuristic Tree       │  Regex-based hierarchical structure for
│     Builder              │  SEC filings (PART/Item/Note headings)
│                          │  Instant, zero LLM calls
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  4. MongoDB Cache        │  Tree, tables, BM25 data persisted in
│                          │  FinanceTreeDB → TreeCollections
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  5. Three-Channel Query  │  Fused retrieval:
│     (Vectorless RAG)     │    ① BM25 keyword search
│                          │    ② Structure tree navigation (LLM)
│                          │    ③ Table header/content lookup
│                          │  → Adaptive weighting → LLM answer
└──────────────────────────┘
```

### Why No Vector Database?

Traditional RAG uses vector similarity search, but **similarity ≠ relevance** for financial documents:
- Vector embeddings **destroy numbers** — `$163.2 billion` becomes a meaningless float array
- Table structure is **flattened** into prose, losing row/column relationships
- BM25 + structured tables keep dollar amounts, percentages, and dates **exact**
- The LLM reasons over the document tree like a human analyst navigating a 10-K

## Quick Start

### 1. Install Dependencies

```bash
cd PageIndexing
pip install -r pageindexing/requirements.txt
```

**Requirements:** `litellm`, `PyPDF2`, `pymupdf`, `pdfplumber`, `pymongo`, `python-dotenv`, `pyyaml`, `python-multipart`

### 2. Set Up API Key & MongoDB

```bash
# Create .env with your LLM provider API key
echo "CEREBRAS_API_KEY=your-key-here" > .env

# Start MongoDB (default: localhost:27017)
# Database: FinanceTreeDB | Collection: TreeCollections
```

### 3. Build a Document Index (CLI)

```bash
# Place your PDF in documents/, then index it:
python run.py index --pdf_path documents/VERIZON_2015_10K.pdf --show-tree

# Use LLM-based tree builder instead of heuristic (slower, uses API):
python run.py index --pdf_path documents/report.pdf --llm-tree
```

### 4. Query the Document (CLI)

```bash
# Interactive mode
python run.py query \
  --tree_path results/VERIZON_2015_10K_structure.json \
  --pdf_path documents/VERIZON_2015_10K.pdf

# Single question
python run.py query \
  --tree_path results/VERIZON_2015_10K_structure.json \
  --pdf_path documents/VERIZON_2015_10K.pdf \
  --question "What was the total revenue?"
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
┌─────────────────────────────────────────────────────────────┐
│                    Three-Channel Fusion                      │
│                                                             │
│  ┌─────────────┐  ┌────────────────┐  ┌─────────────────┐  │
│  │   BM25      │  │  Structure     │  │  Table           │  │
│  │   Keyword   │  │  Tree          │  │  Lookup          │  │
│  │   Search    │  │  Navigation    │  │  (header/content │  │
│  │             │  │  (LLM-driven)  │  │   matching)      │  │
│  └──────┬──────┘  └───────┬────────┘  └────────┬─────────┘  │
│         │                 │                     │            │
│         └─────────────────┼─────────────────────┘            │
│                           ▼                                  │
│                  Adaptive Weighting                           │
│                           │                                  │
│                           ▼                                  │
│                  LLM Answer Generation                       │
│              (with confidence + key figures)                  │
└─────────────────────────────────────────────────────────────┘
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
│   ├── retriever.py                # Three-channel fusion retriever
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
├── results/                        # Generated indexes (structure, tables, bm25)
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

Each document stores: tree structure, table extractions, BM25 index data, page/table/term counts, and timestamps. Documents are auto-loaded from MongoDB on server startup; if MongoDB is unavailable, the app falls back to reading from `results/` JSON files.

## Supported LLM Providers

Uses [LiteLLM](https://docs.litellm.ai/docs/providers) for multi-provider support:

| Provider | Model | Config |
|----------|-------|--------|
| **Cerebras** (current) | Qwen 3 235B | `cerebras/qwen-3-235b-a22b-instruct-2507` |
| Cerebras | Llama 3.1 8B | `cerebras/llama3.1-8b` |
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

| Document | Pages | Tables | BM25 Terms | Status |
|----------|-------|--------|------------|--------|
| Verizon 2015 10-K | 127 | 22 | 31,566 | ✅ Indexed |
| Salesforce 2023 10-K | 152 | — | 35,212 | ✅ Indexed |

## Credits

Inspired by [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) — the original vectorless, reasoning-based RAG framework that achieved 98.7% on FinanceBench.
