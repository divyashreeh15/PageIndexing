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
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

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
from pageindexing.utils import ConfigLoader
from pageindexing import store as db

# ── Globals loaded at startup ───────────────────────────────────────────────
DOCS: dict = {}
MODEL: str = ""
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "documents"
MONGO_OK = False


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

            bm25 = build_bm25_index(extraction)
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
    MODEL = getattr(config, "model", "cerebras/llama3.1-8b")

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
    result = query_document(
        question=question,
        tree_structure=doc["structure"],
        extraction_result=doc["extraction"],
        bm25_index=doc["bm25"],
        model=MODEL,
    )
    # Attach auto-extracted highlight terms for the frontend
    result["highlight_terms"] = _extract_highlight_terms(result)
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

    # Step 2: Build BM25
    bm25 = build_bm25_index(extraction)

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


# ── Run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web.server:app", host="0.0.0.0", port=8000, reload=True)
