"""
Example: End-to-end financial document analysis pipeline.
Demonstrates building an index and querying a financial document.

Usage:
    1. Set your Groq API key: copy .env.example to .env and add your key
    2. Place a PDF in the documents/ folder
    3. Run: python example_pipeline.py
"""

import os
import json
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from pageindexing.tree_builder import build_tree_index
from pageindexing.retriever import query_document
from pageindexing.pdf_parser import get_page_tokens
from pageindexing.utils import ConfigLoader, print_tree


def main():
    # ── Configuration ──
    config = ConfigLoader().load({
        'model': 'groq/llama-3.3-70b-versatile',
        'if_add_node_summary': 'yes',
        'if_add_doc_description': 'yes',
    })

    # ── Find a PDF to process ──
    doc_dir = './documents'
    os.makedirs(doc_dir, exist_ok=True)

    pdf_files = [f for f in os.listdir(doc_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print("=" * 60)
        print("No PDF files found in ./documents/")
        print()
        print("To get started:")
        print("  1. Copy .env.example to .env and add your Groq API key")
        print("     (Get a free key at https://console.groq.com/keys)")
        print()
        print("  2. Place a financial PDF in ./documents/")
        print("     e.g., an annual report, 10-K filing, earnings report")
        print()
        print("  3. Run this script again: python example_pipeline.py")
        print("=" * 60)
        return

    pdf_path = os.path.join(doc_dir, pdf_files[0])
    print(f"Processing: {pdf_path}")
    print("=" * 60)

    # ── Step 1: Build Tree Index ──
    print("\n[1/3] Building hierarchical tree index...")
    print("  (This uses LLM reasoning to generate a document structure)")
    print("  (No vector database needed!)\n")

    result = build_tree_index(pdf_path, config)

    # Save the tree structure
    os.makedirs('./results', exist_ok=True)
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    tree_path = f'./results/{pdf_name}_structure.json'
    with open(tree_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n  Tree saved to: {tree_path}")

    # ── Step 2: Display Document Overview ──
    print("\n[2/3] Document Overview")
    print("-" * 40)
    print(f"  Name: {result.get('doc_name', 'Unknown')}")
    if result.get('doc_description'):
        print(f"  Description: {result['doc_description']}")
    print(f"\n  Structure:")
    print_tree(result['structure'])

    # ── Step 3: Example Queries ──
    print("\n[3/3] Reasoning-based Q&A (Vectorless RAG)")
    print("-" * 40)

    # Load pages for querying
    page_list = get_page_tokens(pdf_path, model=config.model)

    example_questions = [
        "What was the company's total revenue and how did it compare to the previous year?",
        "What are the main risk factors mentioned in this report?",
        "What is the company's outlook and strategic priorities going forward?",
    ]

    for i, question in enumerate(example_questions, 1):
        print(f"\n  Question {i}: {question}")
        print("  " + "-" * 50)

        answer = query_document(
            question=question,
            tree_structure=result['structure'],
            page_list=page_list,
            model=config.model,
        )

        print(f"\n  Answer: {answer['answer']}")
        print(f"  Confidence: {answer['confidence']}")
        print(f"  Source pages: {answer['source_pages']}")
        if answer['key_figures']:
            print(f"  Key figures: {answer['key_figures']}")
        print()

    print("=" * 60)
    print("Done! You can now run interactive queries:")
    print(f"  python run.py query --tree_path {tree_path} --pdf_path {pdf_path}")


if __name__ == '__main__':
    main()
