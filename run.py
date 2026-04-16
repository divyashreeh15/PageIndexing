"""
PageIndexing: Vectorless, Reasoning-based Financial Document RAG
Main entry point with CLI interface.

Architecture: Structure Tree + BM25 Keywords + Table Extraction → LLM Reasoning
No vector embeddings. Numbers stay raw. Tables keep structure.
"""

import argparse
import json
import os
import sys

from pageindexing.table_extractor import extract_tables_and_text, save_extraction
from pageindexing.bm25_index import build_bm25_index
from pageindexing.retriever import interactive_query, query_document
from pageindexing.heuristic_tree import build_heuristic_tree
from pageindexing.utils import ConfigLoader, print_tree


def cmd_index(args):
    """Build tree index + BM25 index + table extraction for a PDF document."""
    if not args.pdf_path.lower().endswith('.pdf'):
        print("Error: File must be a PDF", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.pdf_path):
        print(f"Error: File not found: {args.pdf_path}", file=sys.stderr)
        sys.exit(1)

    pdf_name = os.path.splitext(os.path.basename(args.pdf_path))[0]
    output_dir = args.output_dir or './results'
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Extract tables and text (no LLM needed)
    print("=" * 60)
    print("[Step 1/3] Extracting tables and text from PDF...")
    print("  (pdfplumber preserves table structure — no embeddings)")
    extraction = extract_tables_and_text(args.pdf_path)

    extraction_path = os.path.join(output_dir, f'{pdf_name}_tables.json')
    save_extraction(extraction, extraction_path)
    print(f"  Tables saved to: {extraction_path}")

    # Step 2: Build BM25 keyword index (no LLM needed)
    print("\n[Step 2/3] Building BM25 keyword index...")
    print("  (exact-match for financial terms, dollar amounts, dates)")
    bm25 = build_bm25_index(extraction)

    bm25_path = os.path.join(output_dir, f'{pdf_name}_bm25.json')
    bm25.save(bm25_path)

    # Step 3: Build tree structure (heuristic by default, --llm-tree for LLM)
    print("\n[Step 3/3] Building hierarchical tree structure...")
    if args.llm_tree:
        print("  (LLM-based tree — may be slow on free Groq tier)")
        from pageindexing.tree_builder import build_tree_index
        user_opt = {
            'model': args.model,
            'toc_check_page_num': args.toc_check_pages,
            'max_page_num_each_node': args.max_pages_per_node,
            'max_token_num_each_node': args.max_tokens_per_node,
            'if_add_node_id': args.if_add_node_id,
            'if_add_node_summary': args.if_add_node_summary,
            'if_add_doc_description': args.if_add_doc_description,
            'if_add_node_text': args.if_add_node_text,
        }
        opt = ConfigLoader().load({k: v for k, v in user_opt.items() if v is not None})
        result = build_tree_index(args.pdf_path, opt)
    else:
        print("  (heuristic regex — instant, zero LLM calls)")
        result = build_heuristic_tree(args.pdf_path)

    tree_path = os.path.join(output_dir, f'{pdf_name}_structure.json')
    with open(tree_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n  Tree saved to: {tree_path}")
    print("=" * 60)
    print(f"\nAll indexes built! Files in {output_dir}/:")
    print(f"  {pdf_name}_structure.json  (hierarchical tree)")
    print(f"  {pdf_name}_tables.json     (extracted tables)")
    print(f"  {pdf_name}_bm25.json       (keyword index)")
    print(f"\nTo query: python run.py query --tree_path {tree_path} --pdf_path {args.pdf_path}")

    if args.show_tree:
        print("\n--- Document Tree ---")
        print_tree(result.get('structure', result))


def cmd_query(args):
    """Query a document using fusion retrieval (Structure + BM25 + Tables)."""
    if not os.path.isfile(args.tree_path):
        print(f"Error: Tree file not found: {args.tree_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.pdf_path):
        print(f"Error: PDF not found: {args.pdf_path}", file=sys.stderr)
        sys.exit(1)

    model = args.model or ConfigLoader().load().model

    if args.question:
        from pageindexing.bm25_index import build_bm25_index, BM25Index
        from pageindexing.table_extractor import load_extraction

        with open(args.tree_path, 'r', encoding='utf-8') as f:
            doc_data = json.load(f)
        structure = doc_data.get('structure', doc_data)

        # Try loading saved indexes first (much faster than rebuilding)
        pdf_name = os.path.splitext(os.path.basename(args.pdf_path))[0]
        output_dir = os.path.dirname(args.tree_path) or './results'
        tables_path = os.path.join(output_dir, f'{pdf_name}_tables.json')
        bm25_path = os.path.join(output_dir, f'{pdf_name}_bm25.json')

        if os.path.isfile(tables_path) and os.path.isfile(bm25_path):
            print("Loading saved indexes...")
            extraction = load_extraction(tables_path)
            bm25 = BM25Index.load(bm25_path)
        else:
            print("Building indexes from PDF...")
            extraction = extract_tables_and_text(args.pdf_path)
            bm25 = build_bm25_index(extraction)

        print(f"\nSearching ({len(extraction['table_registry'])} tables, {len(bm25.df)} indexed terms)...")
        result = query_document(
            question=args.question,
            tree_structure=structure,
            extraction_result=extraction,
            bm25_index=bm25,
            model=model,
        )

        print(f"\nAnswer: {result['answer']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Source pages: {result['source_pages']}")
        if result['key_figures']:
            print(f"Key figures: {', '.join(str(f) for f in result['key_figures'])}")
        print(f"Retrieval: BM25→{result['retrieval_details']['bm25_pages']}, "
              f"Structure→{result['retrieval_details']['structure_pages']}, "
              f"Tables→{result['retrieval_details']['table_pages']}")

        if args.output_json:
            print(f"\nFull result:\n{json.dumps(result, indent=2, ensure_ascii=False)}")
    else:
        # Interactive mode
        interactive_query(args.tree_path, args.pdf_path, model)


def cmd_summarize(args):
    """Generate a full summary of a financial document."""
    if not os.path.isfile(args.tree_path):
        print(f"Error: Tree file not found: {args.tree_path}", file=sys.stderr)
        sys.exit(1)

    with open(args.tree_path, 'r', encoding='utf-8') as f:
        doc_data = json.load(f)

    model = args.model or ConfigLoader().load().model
    structure = doc_data.get('structure', doc_data)

    print(f"Document: {doc_data.get('doc_name', 'Unknown')}")
    if doc_data.get('doc_description'):
        print(f"Description: {doc_data['doc_description']}")

    print("\n--- Document Structure ---")
    print_tree(structure if isinstance(structure, list) else [structure])

    # Collect all summaries
    print("\n--- Section Summaries ---")
    _print_summaries(structure)


def _print_summaries(structure, indent=0):
    """Print summaries from the tree."""
    items = structure if isinstance(structure, list) else [structure]
    for item in items:
        title = item.get('title', '')
        summary = item.get('summary', '')
        pages = f"(pp. {item.get('start_index', '?')}-{item.get('end_index', '?')})"
        print(f"\n{'  ' * indent}## {title} {pages}")
        if summary:
            print(f"{'  ' * indent}{summary}")
        if item.get('nodes'):
            _print_summaries(item['nodes'], indent + 1)


def main():
    parser = argparse.ArgumentParser(
        description='PageIndexing: Vectorless Financial Document Summarization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build tree index from a PDF (uses Groq free tier by default)
  python run.py index --pdf_path annual_report.pdf

  # Build with a specific model
  python run.py index --pdf_path report.pdf --model groq/llama-3.3-70b-versatile

  # Query a document interactively
  python run.py query --tree_path results/report_structure.json --pdf_path report.pdf

  # Ask a single question
  python run.py query --tree_path results/report_structure.json --pdf_path report.pdf \\
    --question "What was the total revenue in 2024?"

  # View document summary
  python run.py summarize --tree_path results/report_structure.json
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Index command
    idx_parser = subparsers.add_parser('index', help='Build tree index from a PDF')
    idx_parser.add_argument('--pdf_path', required=True, help='Path to PDF file')
    idx_parser.add_argument('--model', default=None, help='LLM model (default: from config.yaml)')
    idx_parser.add_argument('--output_dir', default=None, help='Output directory (default: ./results)')
    idx_parser.add_argument('--toc-check-pages', type=int, default=None)
    idx_parser.add_argument('--max-pages-per-node', type=int, default=None)
    idx_parser.add_argument('--max-tokens-per-node', type=int, default=None)
    idx_parser.add_argument('--if-add-node-id', type=str, default=None)
    idx_parser.add_argument('--if-add-node-summary', type=str, default=None)
    idx_parser.add_argument('--if-add-doc-description', type=str, default=None)
    idx_parser.add_argument('--if-add-node-text', type=str, default=None)
    idx_parser.add_argument('--show-tree', action='store_true', help='Print tree after building')
    idx_parser.add_argument('--llm-tree', action='store_true',
                            help='Use LLM-based tree builder instead of heuristic (slower, needs API calls)')

    # Query command
    q_parser = subparsers.add_parser('query', help='Query a document with reasoning-based retrieval')
    q_parser.add_argument('--tree_path', required=True, help='Path to tree structure JSON')
    q_parser.add_argument('--pdf_path', required=True, help='Path to source PDF')
    q_parser.add_argument('--question', default=None, help='Question (omit for interactive mode)')
    q_parser.add_argument('--model', default=None, help='LLM model')
    q_parser.add_argument('--output-json', action='store_true', help='Print full JSON result')

    # Summarize command
    s_parser = subparsers.add_parser('summarize', help='Display document summary')
    s_parser.add_argument('--tree_path', required=True, help='Path to tree structure JSON')
    s_parser.add_argument('--model', default=None, help='LLM model')

    args = parser.parse_args()

    if args.command == 'index':
        cmd_index(args)
    elif args.command == 'query':
        cmd_query(args)
    elif args.command == 'summarize':
        cmd_summarize(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
