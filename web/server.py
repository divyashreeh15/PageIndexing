"""
PageIndexing — FastAPI Web Application
Two-page UI: Query (clean) + Trace & Tree Explorer (full evidence).
PDF text highlighting for proof of answer provenance.
Document upload with MongoDB-backed caching.
"""

import os
import re
import sys
import json
import base64
import asyncio
import uuid
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List
from concurrent.futures import ThreadPoolExecutor

import fitz  # PyMuPDF
from fastapi import FastAPI, Request, HTTPException, Query, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pageindexing.table_extractor import extract_tables_and_text, load_extraction, save_extraction, search_tables
from pageindexing.bm25_index import build_bm25_index, BM25Index
from pageindexing.heuristic_tree import build_heuristic_tree
from pageindexing.retriever import query_document
from pageindexing.multi_retriever import DocumentCatalog, DocumentLoader, query_multiple_documents
from pageindexing.graph_rag import FinancialKnowledgeGraph
from pageindexing.multimodal import load_multimodal
from pageindexing.utils import ConfigLoader
from pageindexing.llm import llm_completion
from pageindexing import store as db

# ── Globals loaded at startup ───────────────────────────────────────────────
DOCS: dict = {}
MODEL: str = ""
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "documents"
MONGO_OK = False
_executor = ThreadPoolExecutor(max_workers=4)


def _count_tree_nodes(nodes) -> int:
    count = 0
    items = nodes if isinstance(nodes, list) else [nodes]
    for n in items:
        count += 1
        count += _count_tree_nodes(n.get("nodes", []))
    return count


def _discover_documents():
    """Discover indexed documents from MongoDB cache first, then results/ files."""
    docs = {}

    # ── Try loading from MongoDB cache ──────────────────────────────────
    if MONGO_OK:
        try:
            cached = db.list_documents()
            for summary in cached:
                name = summary["name"]
                pdf_path = DOCS_DIR / f"{summary.get('pdf_filename', name + '.pdf')}"
                if not pdf_path.is_file():
                    # Try to find any PDF in docs dir
                    for p in DOCS_DIR.iterdir():
                        if p.suffix.lower() == ".pdf":
                            pdf_path = p
                            break
                if not pdf_path.is_file():
                    print(f"  Skipping {name}: PDF not found")
                    continue

                full = db.load_document(name)
                if not full:
                    continue

                extraction = full["extraction"]
                bm25_data = full.get("bm25_data")
                if bm25_data:
                    bm25 = BM25Index(k1=bm25_data.get("k1", 1.5), b=bm25_data.get("b", 0.75))
                    for d in bm25_data.get("documents", []):
                        bm25.add_document(page_num=d["page_num"], text=d["raw_text"],
                                          tables_markdown=d.get("tables_markdown", ""))
                else:
                    bm25 = build_bm25_index(extraction)

                docs[name] = {
                    "doc_data": {"structure": full["structure"]},
                    "structure": full["structure"],
                    "extraction": extraction,
                    "bm25": bm25,
                    "pdf_path": str(pdf_path),
                    "total_pages": full.get("total_pages", len(extraction.get("pages", []))),
                    "total_tables": full.get("total_tables", 0),
                    "total_terms": full.get("total_terms", len(bm25.df)),
                    "tree_nodes": full.get("tree_nodes", _count_tree_nodes(full["structure"])),
                }
                print(f"  Loaded from MongoDB: {name}")
        except Exception as e:
            print(f"  MongoDB load error: {e}")

    # ── Fall back to results/ directory for any not in MongoDB ───────────
    if not RESULTS_DIR.is_dir():
        return docs
    for f in sorted(RESULTS_DIR.iterdir()):
        if f.name.endswith("_structure.json"):
            name = f.name.replace("_structure.json", "")
            if name in docs:
                continue  # Already loaded from MongoDB
            tree_path = f
            pdf_path = DOCS_DIR / f"{name}.pdf"
            if not pdf_path.is_file():
                for p in DOCS_DIR.iterdir():
                    if p.suffix.lower() == ".pdf":
                        pdf_path = p
                        break
            if not pdf_path.is_file():
                continue

            with open(tree_path, "r", encoding="utf-8") as fh:
                doc_data = json.load(fh)
            structure = doc_data.get("structure", doc_data)

            tables_cache = RESULTS_DIR / f"{name}_tables.json"
            if tables_cache.is_file():
                print(f"  Loading cached extraction: {tables_cache.name}")
                extraction = load_extraction(str(tables_cache))
            else:
                print(f"  No cache found, extracting from PDF...")
                extraction = extract_tables_and_text(str(pdf_path))
                save_extraction(extraction, str(tables_cache))

            tree_list = structure if isinstance(structure, list) else [structure]
            bm25 = build_bm25_index(extraction, tree_structure=tree_list)
            total_pages = len(extraction["pages"])
            total_tables = len(extraction.get("table_registry", []))

            docs[name] = {
                "doc_data": doc_data,
                "structure": structure,
                "extraction": extraction,
                "bm25": bm25,
                "pdf_path": str(pdf_path),
                "total_pages": total_pages,
                "total_tables": total_tables,
                "total_terms": len(bm25.df),
                "tree_nodes": _count_tree_nodes(structure),
            }
    return docs


def _extract_highlight_terms(result: dict) -> list:
    """Pull dollar amounts, percentages, and plain numbers from answer + key_figures.

    Tables in PDFs often show numbers *without* a dollar sign, so we extract both
    "$17,879" and "17,879" to ensure table cells get highlighted too.
    """
    answer = result.get("answer", "")
    figures = result.get("key_figures", [])
    terms = set()
    for text in [answer] + list(figures):
        # Dollar amounts  →  "$17,879"
        for m in re.findall(r'\$[\d,]+(?:\.\d+)?', text):
            terms.add(m)
            terms.add(m.lstrip('$'))          # plain number variant for tables
        # Percentages     →  "4.37%"
        for m in re.findall(r'[\d,]+(?:\.\d+)?%', text):
            terms.add(m)
        # Bare large numbers (≥4 digits or with comma) not already caught
        for m in re.findall(r'(?<!\$)\b[\d,]{4,}(?:\.\d+)?\b', text):
            terms.add(m)
    # Remove short/noisy terms
    return sorted({t for t in terms if len(t) >= 3}, key=len, reverse=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global DOCS, MODEL, MONGO_OK
    config = ConfigLoader().load({})
    MODEL = getattr(config, "model", "cerebras/qwen-3-235b-a22b-instruct-2507")

    # Check MongoDB
    MONGO_OK = db.is_available()
    print(f"MongoDB: {'connected' if MONGO_OK else 'unavailable (file-only mode)'}")

    # Ensure directories exist
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading documents...")
    DOCS = _discover_documents()
    print(f"Loaded {len(DOCS)} documents: {list(DOCS.keys())}")
    yield


# ── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="PageIndexing", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


# ── HTML Pages ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index_page(request: Request):
    doc_list = [
        {"name": k, "pages": v["total_pages"], "tables": v["total_tables"]}
        for k, v in DOCS.items()
    ]
    return templates.TemplateResponse(
        request, "query.html",
        {"documents": doc_list, "model": MODEL},
    )


@app.get("/trace", response_class=HTMLResponse)
async def trace_page(request: Request):
    doc_list = [
        {"name": k, "pages": v["total_pages"], "tables": v["total_tables"],
         "terms": v["total_terms"], "tree_nodes": v["tree_nodes"]}
        for k, v in DOCS.items()
    ]
    return templates.TemplateResponse(
        request, "trace.html",
        {"documents": doc_list, "model": MODEL},
    )


# ── API Endpoints ───────────────────────────────────────────────────────────

@app.post("/api/query")
async def api_query(request: Request):
    body = await request.json()
    question = body.get("question", "").strip()
    doc_name = body.get("document", "")

    if not question:
        raise HTTPException(400, "Question is required")
    if doc_name not in DOCS:
        raise HTTPException(400, f"Unknown document: {doc_name}")

    doc = DOCS[doc_name]

    # Load optional graph and multimodal data if available
    knowledge_graph = None
    multimodal_data = None
    graph_path = RESULTS_DIR / f"{doc_name}_graph.json"
    mm_path = RESULTS_DIR / f"{doc_name}_multimodal.json"
    if graph_path.exists():
        knowledge_graph = FinancialKnowledgeGraph.load(str(graph_path))
    if mm_path.exists():
        multimodal_data = load_multimodal(str(mm_path))

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, lambda: query_document(
        question=question,
        tree_structure=doc["structure"],
        extraction_result=doc["extraction"],
        bm25_index=doc["bm25"],
        model=MODEL,
        knowledge_graph=knowledge_graph,
        multimodal_data=multimodal_data,
    ))
    # Attach auto-extracted highlight terms for the frontend
    result["highlight_terms"] = _extract_highlight_terms(result)
    return JSONResponse(result)


@app.post("/api/query-multi")
async def api_query_multi(request: Request):
    """Query across multiple (or all) indexed documents."""
    body = await request.json()
    question = body.get("question", "").strip()
    doc_names = body.get("documents", [])  # empty = auto-select
    top_k = body.get("top_k_docs", 2)

    if not question:
        raise HTTPException(400, "Question is required")

    catalog = DocumentCatalog(results_dir=str(RESULTS_DIR))
    loader = DocumentLoader()

    # If specific docs requested, validate them
    specific = doc_names if doc_names else None

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, lambda: query_multiple_documents(
        question=question,
        catalog=catalog,
        loader=loader,
        model=MODEL,
        top_k_docs=top_k,
        specific_docs=specific,
    ))

    # Extract highlight terms from the synthesized answer
    result["highlight_terms"] = _extract_highlight_terms(result)

    # Also extract per-document highlight terms
    for per_doc in result.get("per_document_results", []):
        per_doc["highlight_terms"] = _extract_highlight_terms(per_doc)

    return JSONResponse(result)


@app.get("/api/tree/{doc_name}")
async def api_tree(doc_name: str):
    if doc_name not in DOCS:
        raise HTTPException(404, "Document not found")
    return JSONResponse({
        "structure": DOCS[doc_name]["structure"],
        "stats": {
            "pages": DOCS[doc_name]["total_pages"],
            "tables": DOCS[doc_name]["total_tables"],
            "terms": DOCS[doc_name]["total_terms"],
            "tree_nodes": DOCS[doc_name]["tree_nodes"],
        }
    })


@app.get("/api/page/{doc_name}/{page_num}")
async def api_page_image(doc_name: str, page_num: int, highlight: str = ""):
    """Render a PDF page as PNG with optional text highlighting.

    ?highlight=term1||term2||term3  — terms separated by ||
    Each term is searched on the page; all occurrences get a yellow highlight box.
    """
    if doc_name not in DOCS:
        raise HTTPException(404, "Document not found")
    pdf_path = DOCS[doc_name]["pdf_path"]
    try:
        doc = fitz.open(pdf_path)
        page = doc[page_num - 1]

        # Highlight search terms
        if highlight:
            terms = [t.strip() for t in highlight.split("||") if t.strip()]
            for term in terms:
                rects = page.search_for(term)
                for rect in rects:
                    # Draw a filled yellow rectangle behind the text
                    shape = page.new_shape()
                    shape.draw_rect(rect)
                    shape.finish(color=(1, 0.6, 0), fill=(1, 0.92, 0.3), fill_opacity=0.55, width=0.8)
                    shape.commit()

        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        doc.close()
        return Response(content=img_bytes, media_type="image/png")
    except Exception as e:
        raise HTTPException(500, f"Error rendering page: {e}")


@app.get("/api/tables/{doc_name}")
async def api_tables(doc_name: str, query: str = ""):
    if doc_name not in DOCS:
        raise HTTPException(404, "Document not found")
    registry = DOCS[doc_name]["extraction"].get("table_registry", [])
    if query:
        registry = search_tables(registry, query)
    clean = []
    for t in registry[:30]:
        clean.append({
            "table_id": t.get("table_id", ""),
            "page_num": t.get("page_num", 0),
            "headers": t.get("headers", []),
            "markdown": t.get("markdown", ""),
            "scale": t.get("scale"),
            "footnotes": t.get("footnotes", []),
        })
    return JSONResponse(clean)


@app.get("/api/page-text/{doc_name}/{page_num}")
async def api_page_text(doc_name: str, page_num: int):
    if doc_name not in DOCS:
        raise HTTPException(404, "Document not found")
    for page in DOCS[doc_name]["extraction"]["pages"]:
        if page["page_num"] == page_num:
            return JSONResponse({
                "page_num": page_num,
                "text": page.get("text", "")[:3000],
                "tables": [
                    {"table_id": t.get("table_id"), "markdown": t.get("markdown"), "headers": t.get("headers", [])}
                    for t in page.get("tables", [])
                ],
            })
    raise HTTPException(404, "Page not found")


# ── Upload & Index Endpoint ─────────────────────────────────────────────────

def _index_pdf(pdf_path: str, doc_name: str) -> dict:
    """Run the full indexing pipeline on a PDF file. Returns the loaded doc dict."""
    # Step 1: Extract tables + text
    extraction = extract_tables_and_text(pdf_path)

    # Step 2: Build BM25 (with tree structure for section heading field boost)
    tree_list = structure if isinstance(structure, list) else [structure]
    bm25 = build_bm25_index(extraction, tree_structure=tree_list)

    # Step 3: Build heuristic tree (instant, zero LLM calls)
    tree_result = build_heuristic_tree(pdf_path)
    structure = tree_result.get("structure", tree_result)

    total_pages = len(extraction["pages"])
    total_tables = len(extraction.get("table_registry", []))
    total_terms = len(bm25.df)
    tree_nodes = _count_tree_nodes(structure)

    # Save to results/ directory as well
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_extraction(extraction, str(RESULTS_DIR / f"{doc_name}_tables.json"))
    bm25.save(str(RESULTS_DIR / f"{doc_name}_bm25.json"))
    with open(RESULTS_DIR / f"{doc_name}_structure.json", "w", encoding="utf-8") as f:
        json.dump(tree_result, f, indent=2, ensure_ascii=False)

    # Save to MongoDB if available
    if MONGO_OK:
        try:
            bm25_data = {
                "k1": bm25.k1, "b": bm25.b,
                "documents": [
                    {"page_num": d["page_num"], "raw_text": d["raw_text"],
                     "tables_markdown": d["tables_markdown"]}
                    for d in bm25.documents
                ],
            }
            db.save_document(
                name=doc_name,
                pdf_filename=os.path.basename(pdf_path),
                structure=structure,
                extraction=extraction,
                bm25_data=bm25_data,
                total_pages=total_pages,
                total_tables=total_tables,
                total_terms=total_terms,
                tree_nodes=tree_nodes,
            )
            print(f"  Saved to MongoDB: {doc_name}")
        except Exception as e:
            print(f"  MongoDB save error (data still in files): {e}")

    return {
        "doc_data": tree_result,
        "structure": structure,
        "extraction": extraction,
        "bm25": bm25,
        "pdf_path": pdf_path,
        "total_pages": total_pages,
        "total_tables": total_tables,
        "total_terms": total_terms,
        "tree_nodes": tree_nodes,
    }


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    """Upload a PDF, index it, and add it to the live document set."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    # Sanitize filename
    safe_name = re.sub(r'[^\w\-.]', '_', file.filename)
    pdf_name = os.path.splitext(safe_name)[0]

    # Save uploaded file
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest = DOCS_DIR / safe_name
    try:
        content = await file.read()
        with open(dest, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(500, f"Failed to save file: {e}")

    # Index the document
    try:
        doc_entry = _index_pdf(str(dest), pdf_name)
        DOCS[pdf_name] = doc_entry
    except Exception as e:
        # Clean up on failure
        dest.unlink(missing_ok=True)
        raise HTTPException(500, f"Indexing failed: {e}")

    return JSONResponse({
        "status": "ok",
        "name": pdf_name,
        "pages": doc_entry["total_pages"],
        "tables": doc_entry["total_tables"],
        "terms": doc_entry["total_terms"],
        "tree_nodes": doc_entry["tree_nodes"],
    })


@app.get("/api/documents")
async def api_documents():
    """Return list of all loaded documents."""
    return JSONResponse([
        {"name": k, "pages": v["total_pages"], "tables": v["total_tables"],
         "terms": v["total_terms"], "tree_nodes": v["tree_nodes"]}
        for k, v in DOCS.items()
    ])


# ── Chat Session Store (in-memory, no LangChain) ────────────────────────────

# Session ID → { "messages": [...], "doc": str, "created": float, "retrieval_context": [...] }
_CHAT_SESSIONS: dict = {}
_MAX_SESSIONS = 100
_MAX_HISTORY_TURNS = 20  # keep last N turns to fit in context window


def _get_or_create_session(session_id: str = None, doc_name: str = None) -> tuple[str, dict]:
    """Get existing session or create a new one. Returns (session_id, session)."""
    if session_id and session_id in _CHAT_SESSIONS:
        session = _CHAT_SESSIONS[session_id]
        # Update doc if changed
        if doc_name and doc_name != session.get("doc"):
            session["doc"] = doc_name
        return session_id, session

    # Create new session
    sid = uuid.uuid4().hex[:12]

    # Evict oldest sessions if over limit
    if len(_CHAT_SESSIONS) >= _MAX_SESSIONS:
        oldest = sorted(_CHAT_SESSIONS.items(), key=lambda x: x[1]["created"])
        for old_id, _ in oldest[:len(_CHAT_SESSIONS) - _MAX_SESSIONS + 1]:
            del _CHAT_SESSIONS[old_id]

    _CHAT_SESSIONS[sid] = {
        "messages": [],        # [{role, content, timestamp, ...metadata}]
        "doc": doc_name or "",
        "created": time.time(),
        "retrieval_context": [],  # accumulated context from retrieval results
    }
    return sid, _CHAT_SESSIONS[sid]


def _build_chat_history(session: dict) -> list[dict]:
    """Build LLM-compatible chat history from session messages (last N turns)."""
    history = []
    msgs = session["messages"][-_MAX_HISTORY_TURNS * 2:]  # user+assistant pairs
    for msg in msgs:
        if msg["role"] in ("user", "assistant"):
            history.append({"role": msg["role"], "content": msg["content"]})
    return history


def _build_follow_up_prompt(question: str, session: dict, retrieval_result: dict) -> str:
    """Build a context-enriched prompt for follow-up questions.

    Includes conversation summary + new retrieval context so the LLM
    can answer with full history awareness.
    """
    # Gather prior Q&A pairs as a compact summary
    prior_turns = []
    for msg in session["messages"][-_MAX_HISTORY_TURNS * 2:]:
        if msg["role"] == "user":
            prior_turns.append(f"User: {msg['content']}")
        elif msg["role"] == "assistant":
            # Keep just the answer, not the full metadata
            answer_text = msg.get("answer", msg["content"])
            if len(answer_text) > 400:
                answer_text = answer_text[:400] + "..."
            prior_turns.append(f"Assistant: {answer_text}")

    conversation_summary = "\n".join(prior_turns[-10:])  # last 5 turns

    # Get retrieval context from the current question
    new_context = retrieval_result.get("answer", "")
    source_pages = retrieval_result.get("source_pages", [])
    key_figures = retrieval_result.get("key_figures", [])

    prompt = f"""You are a senior financial analyst in a multi-turn conversation about SEC filings.

CONVERSATION HISTORY:
{conversation_summary}

NEW RETRIEVAL CONTEXT (from document search for the latest question):
Answer from retrieval: {new_context}
Source pages: {source_pages}
Key figures: {', '.join(key_figures) if key_figures else 'None'}

CURRENT QUESTION: {question}

RULES:
- Use the conversation history to understand context and resolve references like "it", "that company", "the same period", etc.
- Use EXACT figures from the retrieval context. Do not round or estimate.
- Cite page numbers for every claim.
- If the question refers to something discussed earlier, use the conversation history.
- If the retrieval context doesn't contain the answer, say so.

Return JSON:
{{
    "answer": "<your answer with exact figures and page citations>",
    "confidence": "high" or "medium" or "low",
    "key_figures": ["$X.XB revenue", "XX% growth", etc.],
    "source_pages": [<page numbers>]
}}"""
    return prompt


@app.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request):
    doc_list = [
        {"name": k, "pages": v["total_pages"], "tables": v["total_tables"]}
        for k, v in DOCS.items()
    ]
    return templates.TemplateResponse(
        request, "chat.html",
        {"documents": doc_list, "model": MODEL},
    )


@app.post("/api/chat")
async def api_chat(request: Request):
    """Chat endpoint with conversation memory.

    Accepts:
        session_id: optional, to continue a conversation
        question: the user's question
        document: which document to search
    Returns:
        session_id, answer, confidence, key_figures, source_pages, highlight_terms
    """
    body = await request.json()
    question = body.get("question", "").strip()
    doc_name = body.get("document", "")
    session_id = body.get("session_id", None)

    if not question:
        raise HTTPException(400, "Question is required")
    if doc_name and doc_name not in DOCS:
        raise HTTPException(400, f"Unknown document: {doc_name}")

    # Get or create session
    sid, session = _get_or_create_session(session_id, doc_name)
    is_follow_up = len(session["messages"]) > 0

    # Add user message to session
    session["messages"].append({
        "role": "user",
        "content": question,
        "timestamp": time.time(),
    })

    doc = DOCS.get(doc_name or session.get("doc", ""))
    if not doc:
        raise HTTPException(400, "No document selected")

    effective_doc = doc_name or session.get("doc", "")

    # Load optional graph and multimodal data
    knowledge_graph = None
    multimodal_data = None
    graph_path = RESULTS_DIR / f"{effective_doc}_graph.json"
    mm_path = RESULTS_DIR / f"{effective_doc}_multimodal.json"
    if graph_path.exists():
        knowledge_graph = FinancialKnowledgeGraph.load(str(graph_path))
    if mm_path.exists():
        multimodal_data = load_multimodal(str(mm_path))

    # Step 1: Always run retrieval to get fresh context
    loop = asyncio.get_event_loop()
    retrieval_result = await loop.run_in_executor(_executor, lambda: query_document(
        question=question,
        tree_structure=doc["structure"],
        extraction_result=doc["extraction"],
        bm25_index=doc["bm25"],
        model=MODEL,
        knowledge_graph=knowledge_graph,
        multimodal_data=multimodal_data,
    ))

    # Step 2: If this is a follow-up, re-synthesize with conversation context
    if is_follow_up:
        follow_up_prompt = _build_follow_up_prompt(question, session, retrieval_result)

        from pageindexing.utils import extract_json
        raw_response = await loop.run_in_executor(
            _executor,
            lambda: llm_completion(model=MODEL, prompt=follow_up_prompt, max_tokens=2000)
        )
        if raw_response:
            parsed = extract_json(raw_response)
            if isinstance(parsed, dict):
                retrieval_result["answer"] = parsed.get("answer", retrieval_result.get("answer", ""))
                retrieval_result["confidence"] = parsed.get("confidence", retrieval_result.get("confidence", "unknown"))
                if parsed.get("key_figures"):
                    retrieval_result["key_figures"] = parsed["key_figures"]
                if parsed.get("source_pages"):
                    retrieval_result["source_pages"] = parsed["source_pages"]

    # Step 3: Add assistant response to session
    answer_text = retrieval_result.get("answer", "No answer generated.")
    session["messages"].append({
        "role": "assistant",
        "content": answer_text,
        "answer": answer_text,
        "confidence": retrieval_result.get("confidence", "unknown"),
        "key_figures": retrieval_result.get("key_figures", []),
        "source_pages": retrieval_result.get("source_pages", []),
        "timestamp": time.time(),
    })

    # Build response
    highlight_terms = _extract_highlight_terms(retrieval_result)
    return JSONResponse({
        "session_id": sid,
        "answer": answer_text,
        "confidence": retrieval_result.get("confidence", "unknown"),
        "key_figures": retrieval_result.get("key_figures", []),
        "source_pages": retrieval_result.get("source_pages", []),
        "highlight_terms": highlight_terms,
        "retrieval_details": retrieval_result.get("retrieval_details", {}),
        "turn": len([m for m in session["messages"] if m["role"] == "user"]),
        "document": effective_doc,
    })


@app.get("/api/chat/history/{session_id}")
async def api_chat_history(session_id: str):
    """Get conversation history for a session."""
    if session_id not in _CHAT_SESSIONS:
        raise HTTPException(404, "Session not found")

    session = _CHAT_SESSIONS[session_id]
    messages = []
    for msg in session["messages"]:
        entry = {
            "role": msg["role"],
            "content": msg["content"],
            "timestamp": msg.get("timestamp", 0),
        }
        if msg["role"] == "assistant":
            entry["confidence"] = msg.get("confidence", "unknown")
            entry["key_figures"] = msg.get("key_figures", [])
            entry["source_pages"] = msg.get("source_pages", [])
            entry["highlight_terms"] = _extract_highlight_terms(msg)
        messages.append(entry)

    return JSONResponse({
        "session_id": session_id,
        "document": session.get("doc", ""),
        "messages": messages,
        "turn_count": len([m for m in messages if m["role"] == "user"]),
    })


@app.delete("/api/chat/{session_id}")
async def api_chat_clear(session_id: str):
    """Clear a chat session."""
    if session_id in _CHAT_SESSIONS:
        del _CHAT_SESSIONS[session_id]
    return JSONResponse({"status": "ok"})


# ── Run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web.server:app", host="0.0.0.0", port=8000, reload=True)
