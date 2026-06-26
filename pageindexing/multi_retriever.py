"""
Multi-document retriever for cross-filing queries.

Loads all indexed documents from the results directory, runs a lightweight
BM25 pre-filter to rank documents by relevance, then performs full
retrieval on the top-k documents and fuses answers.

Supports:
  - Batch indexing of entire PDF directories
  - Cross-document queries ("Compare Adobe and Oracle revenue")
  - Automatic document selection for single-entity queries
  - Merged answer with per-document provenance
"""

import json
import logging
import os
import re
import glob
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .bm25_index import BM25Index
from .table_extractor import load_extraction
from .graph_rag import FinancialKnowledgeGraph
from .multimodal import load_multimodal
from .retriever import query_document
from .llm import llm_completion
from .utils import extract_json

logger = logging.getLogger(__name__)


# ── Document catalog ─────────────────────────────────────────────────────────

class DocumentCatalog:
    """Registry of all indexed documents in a results directory."""

    def __init__(self, results_dir: str = "./results"):
        self.results_dir = results_dir
        self.documents: dict[str, dict] = {}  # doc_name → metadata
        self._scan()

    def _scan(self):
        """Scan results directory and discover indexed documents."""
        if not os.path.isdir(self.results_dir):
            return

        # Find all *_structure.json files — each represents an indexed document
        pattern = os.path.join(self.results_dir, "*_structure.json")
        for struct_path in glob.glob(pattern):
            fname = os.path.basename(struct_path)
            doc_name = fname.replace("_structure.json", "")

            tables_path = os.path.join(self.results_dir, f"{doc_name}_tables.json")
            bm25_path = os.path.join(self.results_dir, f"{doc_name}_bm25.json")

            if not os.path.isfile(tables_path) or not os.path.isfile(bm25_path):
                continue  # incomplete index

            # Optional index files
            graph_path = os.path.join(self.results_dir, f"{doc_name}_graph.json")
            multimodal_path = os.path.join(self.results_dir, f"{doc_name}_multimodal.json")

            # Extract company and year from name (e.g. "ADOBE_2021_10K")
            parts = doc_name.split("_")
            company = parts[0] if parts else doc_name
            year = ""
            filing_type = ""
            for p in parts[1:]:
                if re.match(r"^20\d{2}$", p):
                    year = p
                elif p in ("10K", "10Q", "8K", "10k", "10q", "8k"):
                    filing_type = p.upper()

            self.documents[doc_name] = {
                "doc_name": doc_name,
                "company": company,
                "year": year,
                "filing_type": filing_type,
                "structure_path": struct_path,
                "tables_path": tables_path,
                "bm25_path": bm25_path,
                "graph_path": graph_path if os.path.isfile(graph_path) else None,
                "multimodal_path": multimodal_path if os.path.isfile(multimodal_path) else None,
            }

        logger.info(f"Document catalog: {len(self.documents)} indexed documents found")

    def list_documents(self) -> list[dict]:
        """Return summary of all indexed documents."""
        return [
            {
                "name": d["doc_name"],
                "company": d["company"],
                "year": d["year"],
                "type": d["filing_type"],
                "has_graph": d["graph_path"] is not None,
                "has_multimodal": d["multimodal_path"] is not None,
            }
            for d in self.documents.values()
        ]

    def find_by_company(self, company: str) -> list[dict]:
        """Find all filings for a company (case-insensitive)."""
        company_upper = company.upper()
        return [d for d in self.documents.values() if company_upper in d["company"].upper()]

    def find_by_name(self, doc_name: str) -> Optional[dict]:
        """Find a specific document by exact name."""
        return self.documents.get(doc_name)


# ── Document loader (lazy, cached) ──────────────────────────────────────────

class DocumentLoader:
    """Lazily loads document indexes on demand and caches them."""

    def __init__(self):
        self._cache: dict[str, dict] = {}

    def load(self, doc_meta: dict) -> dict:
        """Load all indexes for a document. Returns cached if already loaded."""
        name = doc_meta["doc_name"]
        if name in self._cache:
            return self._cache[name]

        with open(doc_meta["structure_path"], "r", encoding="utf-8") as f:
            doc_data = json.load(f)
        structure = doc_data.get("structure", doc_data)

        extraction = load_extraction(doc_meta["tables_path"])
        bm25 = BM25Index.load(doc_meta["bm25_path"])

        graph = None
        if doc_meta.get("graph_path"):
            graph = FinancialKnowledgeGraph.load(doc_meta["graph_path"])

        multimodal = None
        if doc_meta.get("multimodal_path"):
            multimodal = load_multimodal(doc_meta["multimodal_path"])

        loaded = {
            "doc_name": name,
            "company": doc_meta["company"],
            "year": doc_meta["year"],
            "structure": structure,
            "extraction": extraction,
            "bm25": bm25,
            "graph": graph,
            "multimodal": multimodal,
            "tables_count": len(extraction.get("table_registry", [])),
            "terms_count": len(bm25.df),
        }
        self._cache[name] = loaded
        return loaded


# ── Multi-document query ─────────────────────────────────────────────────────

def rank_documents_for_query(
    question: str,
    catalog: DocumentCatalog,
    loader: DocumentLoader,
    top_k: int = 3,
) -> list[dict]:
    """
    Rank indexed documents by relevance to a question using BM25 scores.
    Returns top-k documents sorted by aggregate BM25 score.
    """
    doc_scores = []

    for doc_name, doc_meta in catalog.documents.items():
        loaded = loader.load(doc_meta)
        bm25: BM25Index = loaded["bm25"]

        # Get BM25 scores across this document
        results = bm25.search(question, top_k=5)
        if results:
            # Aggregate: sum of top-5 page scores
            total_score = sum(r["score"] for r in results)
            max_score = max(r["score"] for r in results)
        else:
            total_score = 0.0
            max_score = 0.0

        # Boost if company name appears in question
        q_upper = question.upper()
        company = doc_meta["company"].upper()
        name_boost = 50.0 if company in q_upper else 0.0

        # Boost if year appears in question
        year = doc_meta.get("year", "")
        year_boost = 20.0 if year and year in question else 0.0

        final_score = total_score + name_boost + year_boost

        doc_scores.append({
            "doc_name": doc_name,
            "company": doc_meta["company"],
            "year": doc_meta["year"],
            "filing_type": doc_meta["filing_type"],
            "bm25_score": total_score,
            "max_page_score": max_score,
            "name_boost": name_boost,
            "year_boost": year_boost,
            "final_score": final_score,
        })

    doc_scores.sort(key=lambda x: x["final_score"], reverse=True)
    return doc_scores[:top_k]


def query_multiple_documents(
    question: str,
    catalog: DocumentCatalog,
    loader: DocumentLoader,
    model: str,
    top_k_docs: int = 2,
    specific_docs: list[str] = None,
) -> dict:
    """
    Query across multiple indexed documents.

    1. Rank documents by relevance (BM25 pre-filter + name/year matching).
    2. Run full retrieval on top-k documents.
    3. Fuse per-document answers into a final cross-document answer.

    Args:
        specific_docs: If provided, query only these document names (skip ranking).
    """
    # ── Step 1: Select documents ─────────────────────────────────────────
    if specific_docs:
        selected = []
        for name in specific_docs:
            meta = catalog.find_by_name(name)
            if meta:
                selected.append({"doc_name": name, **meta})
            else:
                print(f"  Warning: Document '{name}' not found in catalog, skipping")
        if not selected:
            return {"error": "No valid documents found", "question": question}
        print(f"\n  Querying {len(selected)} specified document(s): {[s['doc_name'] for s in selected]}")
    else:
        print(f"\n  Ranking {len(catalog.documents)} documents for relevance...")
        ranked = rank_documents_for_query(question, catalog, loader, top_k=top_k_docs)
        selected = []
        for r in ranked:
            meta = catalog.find_by_name(r["doc_name"])
            if meta:
                selected.append({**meta, "rank_score": r["final_score"]})
                print(f"    #{len(selected)} {r['doc_name']} (score: {r['final_score']:.1f})")

    if not selected:
        return {"error": "No relevant documents found", "question": question}

    # ── Step 2: Query each document (in parallel) ─────────────────────────
    def _query_one(doc_info):
        doc_name = doc_info["doc_name"]
        print(f"\n{'='*60}")
        print(f"  Querying: {doc_name}")
        print(f"{'='*60}")

        loaded = loader.load(doc_info)
        result = query_document(
            question=question,
            tree_structure=loaded["structure"],
            extraction_result=loaded["extraction"],
            bm25_index=loaded["bm25"],
            model=model,
            knowledge_graph=loaded.get("graph"),
            multimodal_data=loaded.get("multimodal"),
        )
        result["doc_name"] = doc_name
        result["company"] = loaded["company"]
        result["year"] = loaded["year"]
        return result

    per_doc_results = []
    if len(selected) >= 2:
        # Parallel execution for multiple documents
        with ThreadPoolExecutor(max_workers=min(len(selected), 4)) as pool:
            futures = {pool.submit(_query_one, d): d["doc_name"] for d in selected}
            for future in as_completed(futures):
                try:
                    per_doc_results.append(future.result())
                except Exception as e:
                    print(f"  Error querying {futures[future]}: {e}")
    else:
        # Single document — no thread overhead
        for doc_info in selected:
            per_doc_results.append(_query_one(doc_info))

    # ── Step 3: Fuse answers ─────────────────────────────────────────────
    if len(per_doc_results) == 1:
        # Single document — return as-is with doc provenance
        r = per_doc_results[0]
        r["multi_doc"] = False
        return r

    # Multiple documents — ask LLM to synthesize
    print(f"\n{'='*60}")
    print(f"  Synthesizing answers from {len(per_doc_results)} documents...")
    print(f"{'='*60}")

    synthesis_parts = []
    for r in per_doc_results:
        # Include source page content alongside the answer for richer synthesis context.
        # This gives the LLM the actual figures/tables from each document so it can
        # make direct comparisons instead of relying on sometimes-vague per-doc answers.
        source_pages_info = ""
        retrieval_details = r.get('retrieval_details', {})
        reranked = retrieval_details.get('reranked_top5', [])
        if reranked:
            source_pages_info = f"\nTop retrieved pages: {reranked}"

        synthesis_parts.append(
            f"[{r['doc_name']}] (confidence: {r.get('confidence', 'unknown')})\n"
            f"Answer: {r['answer']}\n"
            f"Key figures: {r.get('key_figures', [])}\n"
            f"Source pages: {r.get('source_pages', [])}"
            f"{source_pages_info}"
        )

    synthesis_prompt = f"""You are a senior financial analyst. Multiple SEC filings were queried with this question:

Question: {question}

Per-document answers:
{"".join(chr(10) + '-'*40 + chr(10) + p for p in synthesis_parts)}

Synthesize a single comprehensive answer that:
1. Combines information from all documents
2. Highlights differences between filings/years if relevant
3. Cites which document each figure comes from
4. Resolves any contradictions by noting which filing is more authoritative
5. If per-document answers say data was not found, but key figures ARE present, use those figures directly
6. For comparison questions, provide BOTH values and explicitly state which is higher/lower and by how much

Return JSON:
{{
    "answer": "<synthesized answer with per-document citations>",
    "confidence": "high" or "medium" or "low",
    "key_figures": ["$X.XB from DOC1", "$Y.YB from DOC2"],
    "documents_used": ["DOC1", "DOC2"]
}}"""

    synth_response = llm_completion(model=model, prompt=synthesis_prompt, max_tokens=8192)
    synth_result = extract_json(synth_response)

    if isinstance(synth_result, list):
        synth_result = synth_result[0] if synth_result else {}
    if not isinstance(synth_result, dict):
        synth_result = {"answer": str(synth_result) if synth_result else "Unable to synthesize."}

    # Retry fallback: if synthesis returned empty/failed, retry with plain-text prompt
    synth_answer = synth_result.get("answer", "")
    if not synth_answer or synth_answer in ("Unable to synthesize.", "Unable to synthesize answers.", ""):
        print("        [Retry] Synthesis parse failed — retrying with plain-text prompt...")
        fallback_synth = f"""You are a senior financial analyst. Answer this question by comparing the information from multiple SEC filings.

Question: {question}

{"".join(chr(10) + '='*40 + chr(10) + p for p in synthesis_parts)}

Give a direct, detailed answer comparing the documents. Include specific numbers from each document. Do NOT use JSON formatting."""

        fallback_resp = llm_completion(model=model, prompt=fallback_synth, max_tokens=4096)
        if fallback_resp and fallback_resp.strip():
            synth_result = {
                "answer": fallback_resp.strip(),
                "confidence": "medium",
                "key_figures": synth_result.get("key_figures", []),
                "documents_used": [r["doc_name"] for r in per_doc_results],
            }

    return {
        "question": question,
        "answer": synth_result.get("answer", "Unable to synthesize answers."),
        "confidence": synth_result.get("confidence", "unknown"),
        "key_figures": synth_result.get("key_figures", []),
        "documents_used": [r["doc_name"] for r in per_doc_results],
        "per_document_results": per_doc_results,
        "multi_doc": True,
    }


# ── Batch indexing ───────────────────────────────────────────────────────────

def discover_pdfs(pdf_dir: str, pattern: str = "*.pdf") -> list[str]:
    """Find all PDFs in a directory matching a glob pattern."""
    search = os.path.join(pdf_dir, pattern)
    return sorted(glob.glob(search))


def batch_index(
    pdf_paths: list[str],
    output_dir: str = "./results",
    graph: bool = False,
    model: str = None,
) -> list[str]:
    """
    Index multiple PDFs sequentially.
    Returns list of successfully indexed document names.
    """
    from .table_extractor import extract_tables_and_text, save_extraction
    from .bm25_index import build_bm25_index
    from .heuristic_tree import build_heuristic_tree
    from .graph_rag import build_knowledge_graph

    os.makedirs(output_dir, exist_ok=True)
    indexed = []

    for i, pdf_path in enumerate(pdf_paths, 1):
        pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]

        # Skip if already indexed
        struct_path = os.path.join(output_dir, f"{pdf_name}_structure.json")
        if os.path.isfile(struct_path):
            print(f"  [{i}/{len(pdf_paths)}] {pdf_name} — already indexed, skipping")
            indexed.append(pdf_name)
            continue

        print(f"\n  [{i}/{len(pdf_paths)}] Indexing: {pdf_name}")
        try:
            # Extract
            extraction = extract_tables_and_text(pdf_path)
            save_extraction(extraction, os.path.join(output_dir, f"{pdf_name}_tables.json"))

            # BM25
            bm25 = build_bm25_index(extraction)
            bm25.save(os.path.join(output_dir, f"{pdf_name}_bm25.json"))

            # Tree
            result = build_heuristic_tree(pdf_path)
            with open(struct_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            # Optional: knowledge graph
            if graph and model:
                structure = result.get("structure", result)
                kg = build_knowledge_graph(
                    extraction_result=extraction,
                    tree_structure=structure if isinstance(structure, list) else [structure],
                )
                kg.save(os.path.join(output_dir, f"{pdf_name}_graph.json"))

            pages = len(extraction.get("pages", []))
            tables = len(extraction.get("table_registry", []))
            print(f"           {pages} pages, {tables} tables, {len(bm25.df)} terms")
            indexed.append(pdf_name)

        except Exception as e:
            print(f"           ERROR: {e}")
            logger.error(f"Failed to index {pdf_name}: {e}", exc_info=True)

    return indexed
