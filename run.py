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
from pageindexing.graph_rag import build_knowledge_graph, FinancialKnowledgeGraph
from pageindexing.multimodal import extract_multimodal, save_multimodal, load_multimodal, inject_captions_into_extraction
from pageindexing.multi_retriever import DocumentCatalog, DocumentLoader, query_multiple_documents, batch_index, discover_pdfs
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
    total_steps = 3 + (1 if getattr(args, 'graph', False) else 0) + (1 if getattr(args, 'multimodal', False) else 0)
    step = 0

    step += 1
    print("=" * 60)
    print(f"[Step {step}/{total_steps}] Extracting tables and text from PDF...")
    print("  (pdfplumber preserves table structure — no embeddings)")
    extraction = extract_tables_and_text(args.pdf_path)

    extraction_path = os.path.join(output_dir, f'{pdf_name}_tables.json')
    save_extraction(extraction, extraction_path)
    print(f"  Tables saved to: {extraction_path}")

    # Step 2: Build tree structure (heuristic by default, --llm-tree for LLM)
    # Built BEFORE BM25 so section headings can be used as a boosted field
    step += 1
    print(f"\n[Step {step}/{total_steps}] Building hierarchical tree structure...")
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

    # Extract tree structure for BM25 field boosting
    tree_structure = result.get('structure', result)
    if not isinstance(tree_structure, list):
        tree_structure = [tree_structure]

    # Step 3: Build BM25 keyword index (no LLM needed)
    step += 1
    print(f"\n[Step {step}/{total_steps}] Building BM25 keyword index...")
    print("  (multi-field: section headings, content, tables, footnotes)")

    # If multimodal, inject captions into extraction BEFORE building BM25
    multimodal_data = None
    if getattr(args, 'multimodal', False):
        step += 1
        print(f"\n[Step {step}/{total_steps}] Extracting images & generating captions (MultiFinRAG)...")
        vision_model = getattr(args, 'vision_model', None) or "gemini/gemini-2.0-flash"
        multimodal_data = extract_multimodal(
            args.pdf_path,
            vision_model=vision_model,
            save_images=True,
            output_dir=os.path.join(output_dir, f'{pdf_name}_images'),
        )
        multimodal_path = os.path.join(output_dir, f'{pdf_name}_multimodal.json')
        save_multimodal(multimodal_data, multimodal_path)
        print(f"  Images: {multimodal_data['total_images']} found, {multimodal_data['captioned']} captioned")
        print(f"  Multimodal saved to: {multimodal_path}")

        # Inject captions into extraction so BM25 indexes them
        extraction = inject_captions_into_extraction(extraction, multimodal_data)
        print("  Captions injected into page text for BM25 indexing")

    bm25 = build_bm25_index(extraction, tree_structure=tree_structure)

    bm25_path = os.path.join(output_dir, f'{pdf_name}_bm25.json')
    bm25.save(bm25_path)

    # Optional: Build knowledge graph (GraphRAG)
    if getattr(args, 'graph', False):
        step += 1
        print(f"\n[Step {step}/{total_steps}] Building knowledge graph (GraphRAG)...")
        structure = result.get('structure', result)
        model = args.model or ConfigLoader().load().model
        graph = build_knowledge_graph(
            extraction_result=extraction,
            tree_structure=structure if isinstance(structure, list) else [structure],
            model=model if getattr(args, 'llm_enrich_graph', False) else None,
        )
        graph_path = os.path.join(output_dir, f'{pdf_name}_graph.json')
        graph.save(graph_path)
        print(f"  Knowledge graph: {graph.summary()}")
        print(f"  Graph saved to: {graph_path}")

    print("=" * 60)
    print(f"\nAll indexes built! Files in {output_dir}/:")
    print(f"  {pdf_name}_structure.json  (hierarchical tree)")
    print(f"  {pdf_name}_tables.json     (extracted tables)")
    print(f"  {pdf_name}_bm25.json       (keyword index)")
    if getattr(args, 'graph', False):
        print(f"  {pdf_name}_graph.json      (knowledge graph)")
    if getattr(args, 'multimodal', False):
        print(f"  {pdf_name}_multimodal.json (image captions)")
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
            tree_list = structure if isinstance(structure, list) else [structure]
            bm25 = build_bm25_index(extraction, tree_structure=tree_list)

        # Load knowledge graph if available
        knowledge_graph = None
        graph_path = os.path.join(output_dir, f'{pdf_name}_graph.json')
        if os.path.isfile(graph_path):
            print("Loading knowledge graph...")
            knowledge_graph = FinancialKnowledgeGraph.load(graph_path)
            print(f"  Graph: {knowledge_graph.summary()}")

        # Load multimodal data if available
        multimodal_data = None
        multimodal_path = os.path.join(output_dir, f'{pdf_name}_multimodal.json')
        if os.path.isfile(multimodal_path):
            print("Loading multimodal data...")
            multimodal_data = load_multimodal(multimodal_path)
            print(f"  Images: {multimodal_data.get('total_images', 0)}, captioned: {multimodal_data.get('captioned', 0)}")

        channels = f"{len(extraction['table_registry'])} tables, {len(bm25.df)} indexed terms"
        if knowledge_graph:
            channels += f", {len(knowledge_graph.entities)} graph entities"
        if multimodal_data:
            channels += f", {multimodal_data.get('total_images', 0)} images"
        print(f"\nSearching ({channels})...")

        result = query_document(
            question=args.question,
            tree_structure=structure,
            extraction_result=extraction,
            bm25_index=bm25,
            model=model,
            knowledge_graph=knowledge_graph,
            multimodal_data=multimodal_data,
        )

        print(f"\nAnswer: {result['answer']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Source pages: {result['source_pages']}")
        if result['key_figures']:
            print(f"Key figures: {', '.join(str(f) for f in result['key_figures'])}")
        retrieval = result['retrieval_details']
        print(f"Retrieval: BM25→{retrieval['bm25_pages']}, "
              f"Structure→{retrieval['structure_pages']}, "
              f"Tables→{retrieval['table_pages']}, "
              f"Graph→{retrieval.get('graph_pages', [])}, "
              f"Visual→{retrieval.get('visual_pages', [])}")

        if args.output_json:
            print(f"\nFull result:\n{json.dumps(result, indent=2, ensure_ascii=False)}")
    else:
        # Interactive mode
        interactive_query(args.tree_path, args.pdf_path, model)


def cmd_index_batch(args):
    """Index all PDFs in a directory (or matching a glob pattern)."""
    pdf_dir = args.pdf_dir
    if not os.path.isdir(pdf_dir):
        print(f"Error: Directory not found: {pdf_dir}", file=sys.stderr)
        sys.exit(1)

    pattern = args.pattern or "*.pdf"
    pdfs = discover_pdfs(pdf_dir, pattern)
    if not pdfs:
        print(f"No PDFs found matching '{pattern}' in {pdf_dir}")
        return

    output_dir = args.output_dir or './results'
    model = args.model or ConfigLoader().load().model

    print(f"Found {len(pdfs)} PDF(s) in {pdf_dir}")
    print(f"Output: {output_dir}")
    print("=" * 60)

    indexed = batch_index(
        pdf_paths=pdfs,
        output_dir=output_dir,
        graph=getattr(args, 'graph', False),
        model=model,
    )

    print("\n" + "=" * 60)
    print(f"Batch indexing complete: {len(indexed)}/{len(pdfs)} documents indexed")
    print(f"\nTo query across all documents:")
    print(f"  python run.py query-multi --question \"What was total revenue?\"")


def cmd_query_multi(args):
    """Query across all indexed documents."""
    output_dir = args.output_dir or './results'
    model = args.model or ConfigLoader().load().model

    catalog = DocumentCatalog(results_dir=output_dir)
    if not catalog.documents:
        print("No indexed documents found. Run 'index' or 'index-batch' first.", file=sys.stderr)
        sys.exit(1)

    loader = DocumentLoader()

    # List mode
    if args.list:
        docs = catalog.list_documents()
        print(f"\n{len(docs)} indexed document(s) in {output_dir}:\n")
        print(f"  {'Name':<40} {'Company':<20} {'Year':<6} {'Type':<6} {'Graph':<6} {'Visual':<6}")
        print(f"  {'-'*40} {'-'*20} {'-'*6} {'-'*6} {'-'*6} {'-'*6}")
        for d in docs:
            print(f"  {d['name']:<40} {d['company']:<20} {d['year']:<6} {d['type']:<6} "
                  f"{'✓' if d['has_graph'] else '—':<6} {'✓' if d['has_multimodal'] else '—':<6}")
        return

    if not args.question:
        # Interactive multi-doc mode
        print(f"\nLoaded {len(catalog.documents)} documents:")
        for d in catalog.list_documents():
            print(f"  • {d['name']} ({d['company']} {d['year']} {d['type']})")
        print("\nAsk questions across all documents (type 'quit' to exit):\n")

        while True:
            try:
                question = input("Q: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ('quit', 'exit', 'q'):
                break
            if not question:
                continue

            result = query_multiple_documents(
                question=question,
                catalog=catalog,
                loader=loader,
                model=model,
                top_k_docs=args.top_k_docs or 2,
                specific_docs=args.docs,
            )

            print(f"\nA: {result.get('answer', 'No answer')}")
            print(f"Confidence: {result.get('confidence', 'unknown')}")
            if result.get('documents_used'):
                print(f"Documents used: {result['documents_used']}")
            if result.get('key_figures'):
                print(f"Key figures: {', '.join(str(f) for f in result['key_figures'])}")
            print()
        return

    # Single question mode
    print(f"Searching across {len(catalog.documents)} documents...")

    result = query_multiple_documents(
        question=args.question,
        catalog=catalog,
        loader=loader,
        model=model,
        top_k_docs=args.top_k_docs or 2,
        specific_docs=args.docs,
    )

    print(f"\nAnswer: {result.get('answer', 'No answer')}")
    print(f"Confidence: {result.get('confidence', 'unknown')}")
    if result.get('documents_used'):
        print(f"Documents used: {result['documents_used']}")
    if result.get('key_figures'):
        print(f"Key figures: {', '.join(str(f) for f in result['key_figures'])}")

    if result.get('multi_doc') and result.get('per_document_results'):
        print(f"\n--- Per-Document Breakdown ---")
        for r in result['per_document_results']:
            print(f"\n  [{r['doc_name']}]")
            print(f"  {r['answer'][:200]}...")

    if args.output_json:
        # Remove per-doc details for cleaner output
        clean = {k: v for k, v in result.items() if k != 'per_document_results'}
        print(f"\nFull result:\n{json.dumps(clean, indent=2, ensure_ascii=False)}")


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

  # Build with knowledge graph (GraphRAG)
  python run.py index --pdf_path report.pdf --graph

  # Build with multimodal image extraction (MultiFinRAG)
  python run.py index --pdf_path report.pdf --multimodal --vision-model gemini/gemini-2.0-flash

  # Build with all channels enabled
  python run.py index --pdf_path report.pdf --graph --multimodal

  # Build with a specific model
  python run.py index --pdf_path report.pdf --model groq/llama-3.3-70b-versatile

  # Query a document interactively
  python run.py query --tree_path results/report_structure.json --pdf_path report.pdf

  # Ask a single question (auto-loads graph + multimodal if indexed)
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
    idx_parser.add_argument('--graph', action='store_true',
                            help='Build a knowledge graph (GraphRAG) for entity-relationship retrieval')
    idx_parser.add_argument('--llm-enrich-graph', action='store_true',
                            help='Use LLM to discover non-obvious relationships in the knowledge graph')
    idx_parser.add_argument('--multimodal', action='store_true',
                            help='Extract and caption images/charts (MultiFinRAG) for visual content retrieval')
    idx_parser.add_argument('--vision-model', default=None,
                            help='Vision LLM model for image captioning (default: gemini/gemini-2.0-flash)')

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

    # Batch index command
    bi_parser = subparsers.add_parser('index-batch', help='Index all PDFs in a directory')
    bi_parser.add_argument('--pdf_dir', required=True, help='Directory containing PDF files')
    bi_parser.add_argument('--pattern', default=None, help='Glob pattern for PDF files (default: *.pdf)')
    bi_parser.add_argument('--output_dir', default=None, help='Output directory (default: ./results)')
    bi_parser.add_argument('--model', default=None, help='LLM model')
    bi_parser.add_argument('--graph', action='store_true', help='Build knowledge graphs for each document')

    # Multi-document query command
    mq_parser = subparsers.add_parser('query-multi', help='Query across all indexed documents')
    mq_parser.add_argument('--question', default=None, help='Question (omit for interactive mode)')
    mq_parser.add_argument('--docs', nargs='+', default=None,
                           help='Specific document names to query (e.g. ADOBE_2021_10K ORACLE_2019_10K)')
    mq_parser.add_argument('--top-k-docs', type=int, default=None,
                           help='Max documents to query (default: 2)')
    mq_parser.add_argument('--output_dir', default=None, help='Results directory (default: ./results)')
    mq_parser.add_argument('--model', default=None, help='LLM model')
    mq_parser.add_argument('--output-json', action='store_true', help='Print full JSON result')
    mq_parser.add_argument('--list', action='store_true', help='List all indexed documents and exit')

    args = parser.parse_args()

    if args.command == 'index':
        cmd_index(args)
    elif args.command == 'query':
        cmd_query(args)
    elif args.command == 'summarize':
        cmd_summarize(args)
    elif args.command == 'index-batch':
        cmd_index_batch(args)
    elif args.command == 'query-multi':
        cmd_query_multi(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
