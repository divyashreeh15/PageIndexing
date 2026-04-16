# PageIndexing: Vectorless Financial Document Summarization

A reasoning-based RAG (Retrieval-Augmented Generation) system for financial document analysis — inspired by [VectifyAI's PageIndex](https://github.com/VectifyAI/PageIndex) which achieved **98.7% accuracy** on FinanceBench.

**No vector database. No chunking. No embeddings.** Just LLM reasoning over document structure.

## How It Works

```
PDF Document
     │
     ▼
┌─────────────────────┐
│  1. Extract Pages   │  PyPDF2 extracts text from each page
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  2. Detect TOC      │  LLM checks if document has a table of contents
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  3. Build Tree      │  LLM generates hierarchical structure
│     Index           │  (like a smart table of contents)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  4. Verify &        │  LLM verifies each section maps to correct pages
│     Self-Correct    │  Auto-fixes incorrect assignments
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  5. Summarize       │  LLM generates summaries for each section
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  6. Query (RAG)     │  Reasoning-based retrieval:
│                     │  LLM reads tree → reasons about relevant sections
│                     │  → extracts pages → generates answer
└─────────────────────┘
```

### Why No Vector Database?

Traditional RAG uses vector similarity search, but **similarity ≠ relevance**. When analyzing financial reports:
- Vector search might retrieve paragraphs with similar words but wrong context
- Reasoning-based retrieval navigates the document structure like a human expert
- The LLM reasons about *which sections* are relevant, then reads them

## Quick Start

### 1. Install Dependencies

```bash
cd PageIndexing
pip install -r requirements.txt
```

### 2. Get a Free Groq API Key

1. Go to [console.groq.com/keys](https://console.groq.com/keys)
2. Create a free API key
3. Create a `.env` file:

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 3. Build a Document Index

```bash
# Place your PDF in the documents/ folder, then:
python run.py index --pdf_path documents/annual_report.pdf --show-tree
```

### 4. Query the Document

```bash
# Interactive mode
python run.py query \
  --tree_path results/annual_report_structure.json \
  --pdf_path documents/annual_report.pdf

# Single question
python run.py query \
  --tree_path results/annual_report_structure.json \
  --pdf_path documents/annual_report.pdf \
  --question "What was the total revenue in 2024?"
```

### 5. View Summary

```bash
python run.py summarize --tree_path results/annual_report_structure.json
```

### 6. Full Pipeline Example

```bash
# Runs index → summarize → example queries end-to-end
python example_pipeline.py
```

## Project Structure

```
PageIndexing/
├── run.py                      # CLI entry point (index, query, summarize)
├── example_pipeline.py         # End-to-end demo script
├── config.yaml                 # Default configuration
├── requirements.txt            # Python dependencies
├── .env.example                # API key template
├── pageindexing/
│   ├── __init__.py
│   ├── llm.py                  # LLM abstraction (Groq/LiteLLM)
│   ├── pdf_parser.py           # PDF text extraction
│   ├── tree_builder.py         # Hierarchical tree index generation
│   ├── summarizer.py           # Section summarization
│   ├── retriever.py            # Reasoning-based retrieval (vectorless RAG)
│   └── utils.py                # Config, JSON parsing, tree helpers
├── documents/                  # Place your PDFs here
├── results/                    # Generated tree structures
└── logs/                       # Processing logs
```

## Supported LLM Providers

Uses [LiteLLM](https://docs.litellm.ai/docs/providers) for multi-provider support. Any LiteLLM-compatible model works:

| Provider | Model | Free? | Config |
|----------|-------|-------|--------|
| **Groq** | Llama 3.3 70B | Yes (free tier) | `groq/llama-3.3-70b-versatile` |
| Groq | Llama 3.1 8B | Yes (free tier) | `groq/llama-3.1-8b-instant` |
| Groq | Gemma 2 9B | Yes (free tier) | `groq/gemma2-9b-it` |
| OpenAI | GPT-4o | No | `gpt-4o` |
| Anthropic | Claude Sonnet | No | `anthropic/claude-sonnet-4-6` |

To change the model, edit `config.yaml` or use the `--model` flag:

```bash
python run.py index --pdf_path report.pdf --model groq/llama-3.1-8b-instant
```

## Example Output

A tree structure generated from a Federal Reserve annual report:

```json
{
  "doc_name": "fed_annual_report_2023",
  "doc_description": "Federal Reserve Board 2023 Annual Report covering monetary policy, financial stability, and supervision.",
  "structure": [
    {
      "title": "Monetary Policy and Economic Developments",
      "node_id": "0001",
      "start_index": 5,
      "end_index": 20,
      "summary": "The Federal Reserve maintained its focus on reducing inflation...",
      "nodes": [
        {
          "title": "Monetary Policy Actions",
          "node_id": "0002",
          "start_index": 5,
          "end_index": 12,
          "summary": "The FOMC raised the federal funds rate target range..."
        }
      ]
    }
  ]
}
```

## Configuration

Edit `config.yaml` for defaults:

```yaml
model: "groq/llama-3.3-70b-versatile"
toc_check_page_num: 20          # Pages to scan for table of contents
max_page_num_each_node: 10      # Max pages per tree node
max_token_num_each_node: 20000  # Max tokens per node
if_add_node_id: "yes"
if_add_node_summary: "yes"
if_add_doc_description: "yes"
if_add_node_text: "no"          # Set to "yes" to include raw text
```

## Credits

Inspired by [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) — the original vectorless, reasoning-based RAG framework that achieved 98.7% on FinanceBench.
