"""
PageIndexing — Streamlit Dashboard UI
Full traceability: see which pages, tables, and sections contributed to each answer.
"""

import os
import json
import base64
import streamlit as st
import fitz  # PyMuPDF

from pageindexing.table_extractor import extract_tables_and_text, search_tables
from pageindexing.bm25_index import build_bm25_index, BM25Index
from pageindexing.retriever import query_document
from pageindexing.utils import ConfigLoader


# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PageIndexing — Financial Document RAG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark-accented header bar */
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5986 100%);
        padding: 1.2rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #b0c4de; margin: 0.3rem 0 0 0; font-size: 0.95rem; }

    /* Metric cards */
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .value { font-size: 1.6rem; font-weight: 700; color: #1e3a5f; }
    .metric-card .label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }

    /* Confidence badges */
    .badge-high   { background: #dcfce7; color: #166534; padding: 2px 10px; border-radius: 12px; font-weight: 600; font-size: 0.85rem; }
    .badge-medium { background: #fef9c3; color: #854d0e; padding: 2px 10px; border-radius: 12px; font-weight: 600; font-size: 0.85rem; }
    .badge-low    { background: #fecaca; color: #991b1b; padding: 2px 10px; border-radius: 12px; font-weight: 600; font-size: 0.85rem; }

    /* Channel pill tags */
    .channel-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 14px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 4px;
        margin-bottom: 4px;
    }
    .channel-bm25      { background: #dbeafe; color: #1e40af; }
    .channel-structure  { background: #ede9fe; color: #5b21b6; }
    .channel-table      { background: #fce7f3; color: #9d174d; }

    /* Page highlight box */
    .page-ref {
        display: inline-block;
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #334155;
        margin: 2px;
        cursor: pointer;
    }
    .page-ref:hover { background: #dbeafe; border-color: #93c5fd; }

    /* Table zoom container */
    .table-zoom {
        border: 2px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        background: white;
        overflow-x: auto;
        margin-bottom: 0.8rem;
    }

    /* Answer box */
    .answer-box {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        font-size: 1rem;
        line-height: 1.6;
    }

    /* Section in sidebar */
    .sidebar-section {
        background: #f8fafc;
        border-radius: 8px;
        padding: 0.7rem;
        margin-bottom: 0.5rem;
        border: 1px solid #e2e8f0;
    }

    div[data-testid="stExpander"] { border: 1px solid #e2e8f0; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Helper functions ────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_document(pdf_path: str, tree_path: str):
    """Load and cache PDF extraction, tree structure, and BM25 index."""
    # Tree structure
    with open(tree_path, "r", encoding="utf-8") as f:
        doc_data = json.load(f)
    structure = doc_data.get("structure", doc_data)

    # Table/text extraction
    extraction = extract_tables_and_text(pdf_path)

    # BM25
    bm25 = build_bm25_index(extraction)

    return doc_data, structure, extraction, bm25


def render_pdf_page(pdf_path: str, page_num: int, highlight_bboxes=None, zoom: float = 2.0) -> bytes:
    """Render a single PDF page as a PNG image. Optionally highlight table bboxes."""
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]  # 0-indexed
    mat = fitz.Matrix(zoom, zoom)

    if highlight_bboxes:
        for bbox in highlight_bboxes:
            rect = fitz.Rect(bbox)
            annot = page.add_rect_annot(rect)
            annot.set_colors(stroke=(0.12, 0.35, 0.75), fill=(0.12, 0.35, 0.75))
            annot.set_opacity(0.15)
            annot.set_border(width=2)
            annot.update()

    pix = page.get_pixmap(matrix=mat)
    doc.close()
    return pix.tobytes("png")


def render_table_crop(pdf_path: str, page_num: int, bbox: list, padding: int = 10, zoom: float = 3.0) -> bytes:
    """Render a zoomed-in crop of a specific table from the PDF."""
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    rect = fitz.Rect(
        bbox[0] - padding,
        bbox[1] - padding,
        bbox[2] + padding,
        bbox[3] + padding,
    )
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, clip=rect)
    doc.close()
    return pix.tobytes("png")


def confidence_badge(conf: str) -> str:
    c = conf.lower() if conf else "unknown"
    if c == "high":
        return '<span class="badge-high">HIGH</span>'
    elif c == "medium":
        return '<span class="badge-medium">MEDIUM</span>'
    else:
        return '<span class="badge-low">LOW</span>'


def channel_tags(details: dict) -> str:
    parts = []
    if details.get("bm25_pages"):
        parts.append(f'<span class="channel-tag channel-bm25">BM25 → pages {", ".join(str(p) for p in details["bm25_pages"])}</span>')
    if details.get("structure_pages"):
        parts.append(f'<span class="channel-tag channel-structure">Structure → pages {", ".join(str(p) for p in details["structure_pages"])}</span>')
    if details.get("table_pages"):
        parts.append(f'<span class="channel-tag channel-table">Tables → pages {", ".join(str(p) for p in details["table_pages"])}</span>')
    return " ".join(parts)


def count_tree_nodes(nodes):
    """Count total nodes in the tree structure."""
    count = 0
    items = nodes if isinstance(nodes, list) else [nodes]
    for n in items:
        count += 1
        count += count_tree_nodes(n.get("nodes", []))
    return count


def render_tree_sidebar(nodes, depth=0):
    """Render tree structure in the sidebar."""
    items = nodes if isinstance(nodes, list) else [nodes]
    for node in items:
        indent = "&nbsp;" * (depth * 4)
        title = node.get("title", "Untitled")
        pages = f"pp. {node.get('start_index', '?')}–{node.get('end_index', '?')}"
        st.markdown(
            f'{indent}{"📂" if node.get("nodes") else "📄"} **{title}** <small style="color:#94a3b8">({pages})</small>',
            unsafe_allow_html=True,
        )
        if node.get("nodes"):
            render_tree_sidebar(node["nodes"], depth + 1)


# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📊 PageIndexing — Financial Document RAG</h1>
    <p>Vectorless retrieval with full traceability. See exactly where every number comes from.</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar: Document Selection ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📁 Document Selection")

    results_dir = "./results"
    docs_dir = "./documents"

    # Discover available indexed documents
    structure_files = sorted(
        f for f in os.listdir(results_dir)
        if f.endswith("_structure.json")
    ) if os.path.isdir(results_dir) else []

    if not structure_files:
        st.error("No indexed documents found in `results/`. Run `python run.py index` first.")
        st.stop()

    all_doc_names = [f.replace("_structure.json", "") for f in structure_files]

    # Helper: find PDF for a document name
    def _find_pdf(doc_name):
        candidates = [
            os.path.join(docs_dir, f"{doc_name}.pdf"),
            os.path.join(docs_dir, f"{doc_name.replace('_', ' ')}.pdf"),
        ]
        pdfs_sub = os.path.join(docs_dir, "pdfs")
        if os.path.isdir(pdfs_sub):
            candidates.append(os.path.join(pdfs_sub, f"{doc_name}.pdf"))
        return next((p for p in candidates if os.path.isfile(p)), None)

    # Build map of docs that have a matching PDF
    docs_with_pdf = {name: _find_pdf(name) for name in all_doc_names if _find_pdf(name)}

    # Toggle: show only docs with PDFs, or show all
    show_all = st.checkbox("Show all indexed (even without PDF)", value=False)

    if show_all:
        doc_names = all_doc_names
    else:
        doc_names = sorted(docs_with_pdf.keys())

    if not doc_names:
        st.error("No documents with matching PDFs found in `documents/`.")
        st.stop()

    selected_docs = st.multiselect(
        "Select Document(s)",
        doc_names,
        default=[doc_names[0]] if doc_names else [],
        help="Select one or more indexed documents to query.",
    )

    if not selected_docs:
        st.warning("Select at least one document.")
        st.stop()

    # ── Upload a new PDF ──
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_file is not None:
        save_path = os.path.join(docs_dir, uploaded_file.name)
        if not os.path.isfile(save_path):
            os.makedirs(docs_dir, exist_ok=True)
            with open(save_path, "wb") as out_f:
                out_f.write(uploaded_file.getbuffer())
            st.success(f"✅ Saved: {uploaded_file.name}")
            st.info(f"Now index it: `python run.py index --pdf_path documents/{uploaded_file.name}`")
            st.rerun()
        else:
            st.caption(f"✓ Already exists: {uploaded_file.name}")
    st.markdown("---")

    # Resolve file paths for each selected document
    doc_configs = {}
    for doc_name in selected_docs:
        tree_path = os.path.join(results_dir, f"{doc_name}_structure.json")
        pdf_path = docs_with_pdf.get(doc_name) or _find_pdf(doc_name)
        if not pdf_path:
            st.error(f"⚠️ PDF not found for `{doc_name}`. Place `{doc_name}.pdf` in `documents/` or upload it above.")
            st.stop()
        doc_configs[doc_name] = {"tree_path": tree_path, "pdf_path": pdf_path}
        st.caption(f"📄 `{os.path.basename(pdf_path)}`")

    # Config
    config = ConfigLoader().load({})
    model = getattr(config, "model", "cerebras/llama3.1-8b")
    st.markdown("---")
    st.markdown(f"**Model:** `{model}`")


# ── Load all selected documents ─────────────────────────────────────────────
loaded_docs = {}
with st.spinner("Loading document indexes..."):
    for doc_name, cfg in doc_configs.items():
        doc_data, structure, extraction, bm25 = load_document(cfg["pdf_path"], cfg["tree_path"])
        loaded_docs[doc_name] = {
            "doc_data": doc_data,
            "structure": structure,
            "extraction": extraction,
            "bm25": bm25,
            "pdf_path": cfg["pdf_path"],
        }


# ── Sidebar: Document info metrics (per selected doc) ───────────────────────
with st.sidebar:
    for doc_name, ld in loaded_docs.items():
        extraction = ld["extraction"]
        bm25 = ld["bm25"]
        structure = ld["structure"]
        total_pages = len(extraction["pages"])
        total_tables = len(extraction.get("table_registry", []))
        total_terms = len(bm25.df)
        tree_nodes = count_tree_nodes(structure) if structure else 0

        st.markdown(f"### 📊 {doc_name}")
        c1, c2 = st.columns(2)
        c1.metric("Pages", total_pages)
        c2.metric("Tables", total_tables)
        c1.metric("BM25 Terms", f"{total_terms:,}")
        c2.metric("Tree Nodes", tree_nodes)

        with st.expander("🌳 Document Structure", expanded=False):
            render_tree_sidebar(structure)
        st.markdown("---")


# ── Main: Query Section ────────────────────────────────────────────────────
st.markdown("### 🔍 Ask a Question")

col_q, col_btn = st.columns([5, 1])
with col_q:
    question = st.text_input(
        "Question",
        placeholder="e.g., What was total revenue in 2015?",
        label_visibility="collapsed",
    )
with col_btn:
    run_query = st.button("Search", type="primary", width="stretch")

# Example questions
with st.expander("💡 Example questions", expanded=False):
    examples = [
        "What was total revenue in 2015?",
        "What were the capital expenditures?",
        "How many wireless retail connections did Verizon have?",
        "What was the operating income for Wireless vs Wireline?",
        "What are the main risk factors?",
        "What was net income attributable to Verizon?",
        "How much long-term debt did Verizon have?",
        "What was the total number of employees?",
        "What were the cash and cash equivalents at year end?",
        "What was the earnings per share (EPS)?",
    ]
    row1 = st.columns(5)
    row2 = st.columns(5)
    for i, ex in enumerate(examples[:5]):
        if row1[i].button(ex, key=f"ex_{i}", width="stretch"):
            question = ex
            run_query = True
    for i, ex in enumerate(examples[5:]):
        if row2[i].button(ex, key=f"ex_{i+5}", width="stretch"):
            question = ex
            run_query = True


# ── Execute query ───────────────────────────────────────────────────────────
if run_query and question:
    with st.spinner("Reasoning over document structure..."):
        all_results = {}
        for doc_name, ld in loaded_docs.items():
            all_results[doc_name] = query_document(
                question=question,
                tree_structure=ld["structure"],
                extraction_result=ld["extraction"],
                bm25_index=ld["bm25"],
                model=model,
            )

    # Store results in session state for persistence
    st.session_state["last_results"] = all_results
    st.session_state["last_question"] = question

# Display results if available
if "last_results" in st.session_state:
    all_results = st.session_state["last_results"]
    question = st.session_state["last_question"]

    st.markdown("---")
    st.markdown("### 💬 Answers")

    doc_tabs = st.tabs([f"📄 {doc_name}" for doc_name in all_results])

    for tab, (doc_name, result) in zip(doc_tabs, all_results.items()):
        ld = loaded_docs[doc_name]
        pdf_path = ld["pdf_path"]
        extraction = ld["extraction"]
        details = result.get("retrieval_details", {})

        with tab:
            # ── Answer Panel ─────────────────────────────────────────────
            conf_html = confidence_badge(result.get("confidence", ""))
            channels_html = channel_tags(details)
            st.markdown(f"**Confidence:** {conf_html} &nbsp;&nbsp; {channels_html}", unsafe_allow_html=True)

            st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

            if result.get("key_figures"):
                st.markdown("**Key Figures:**")
                fig_cols = st.columns(min(len(result["key_figures"]), 4))
                for i, fig in enumerate(result["key_figures"][:4]):
                    fig_cols[i].markdown(
                        f'<div class="metric-card"><div class="value">{fig}</div></div>',
                        unsafe_allow_html=True,
                    )

            if result.get("reasoning"):
                with st.expander("🧠 LLM Reasoning", expanded=False):
                    st.info(result["reasoning"])

            # ── Traceability Panel ────────────────────────────────────────
            st.markdown("---")
            st.markdown("#### 🔗 Source Traceability")

            source_pages = result.get("source_pages", [])
            page_pills = " ".join(f'<span class="page-ref">Page {p}</span>' for p in source_pages)
            st.markdown(f"**Source pages:** {page_pills}", unsafe_allow_html=True)

            trace_col1, trace_col2, trace_col3 = st.columns(3)
            with trace_col1:
                st.markdown("**🔵 BM25 Keyword Hits**")
                for p in details.get("bm25_pages", []):
                    st.markdown(f"- Page {p}")
            with trace_col2:
                st.markdown("**🟣 Structure Navigation**")
                for p in details.get("structure_pages", []):
                    st.markdown(f"- Page {p}")
            with trace_col3:
                st.markdown("**🔴 Table Matches**")
                for p in details.get("table_pages", []):
                    st.markdown(f"- Page {p}")

            # ── PDF Page Viewer + Table Zoom ──────────────────────────────
            st.markdown("---")
            st.markdown("#### 📄 Source Pages & Tables")

            if source_pages:
                selected_page = st.selectbox(
                    "Jump to page",
                    source_pages,
                    format_func=lambda p: f"Page {p}",
                    key=f"page_sel_{doc_name}",
                )

                view_col, table_col = st.columns([3, 2])

                with view_col:
                    page_tables = []
                    for page_data in extraction["pages"]:
                        if page_data["page_num"] == selected_page:
                            page_tables = page_data.get("tables", [])
                            break

                    highlight_bboxes = [t["bbox"] for t in page_tables if t.get("bbox")]
                    try:
                        page_img = render_pdf_page(pdf_path, selected_page, highlight_bboxes)
                        st.image(page_img, caption=f"Page {selected_page}", width="stretch")
                    except Exception as e:
                        st.error(f"Could not render page {selected_page}: {e}")

                with table_col:
                    st.markdown("**Tables on this page:**")
                    if not page_tables:
                        st.caption("No tables detected on this page.")
                    else:
                        for tbl in page_tables:
                            with st.expander(f"📊 {tbl['table_id']} — {', '.join(tbl.get('headers', [])[:3])}", expanded=True):
                                if tbl.get("bbox"):
                                    try:
                                        crop_img = render_table_crop(pdf_path, selected_page, tbl["bbox"])
                                        st.image(crop_img, caption="Table from PDF (zoomed)", width="stretch")
                                    except Exception:
                                        pass
                                if tbl.get("scale"):
                                    st.caption(f"📐 Scale: {tbl['scale']}")
                                st.markdown(tbl["markdown"])
                                if tbl.get("footnotes"):
                                    st.markdown("**Footnotes:**")
                                    for fn in tbl["footnotes"]:
                                        st.caption(f"{fn.get('marker', '')} {fn.get('text', '')}")

            # ── Full Table Registry ───────────────────────────────────────
            st.markdown("---")
            st.markdown("#### 📋 All Matched Tables for This Query")

            table_registry = extraction.get("table_registry", [])
            matched = search_tables(table_registry, question)

            if not matched:
                st.caption("No tables matched the query keywords.")
            else:
                for i, tbl in enumerate(matched[:10]):
                    with st.expander(
                        f"Table {tbl['table_id']} — Page {tbl['page_num']} | {', '.join(tbl.get('headers', [])[:3])}",
                        expanded=(i < 3),
                    ):
                        top_row = st.columns([2, 1])
                        with top_row[0]:
                            st.markdown(tbl["markdown"])
                        with top_row[1]:
                            if tbl.get("bbox"):
                                try:
                                    crop_img = render_table_crop(pdf_path, tbl["page_num"], tbl["bbox"])
                                    st.image(crop_img, caption="PDF table (zoomed)", width="stretch")
                                except Exception:
                                    st.caption("Could not render table crop.")
                            if tbl.get("scale"):
                                st.caption(f"📐 Scale: {tbl['scale']}")
