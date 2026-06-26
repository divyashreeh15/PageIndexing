"""
GraphRAG: Knowledge-graph retrieval channel for financial documents.

Builds a lightweight entity-relationship graph from extracted document content:
  - Entities: companies, metrics, time periods, financial line items, segments
  - Relationships: "reports_metric", "in_period", "belongs_to_section", "related_to"

At query time the LLM maps the question to graph entities, then walks edges to
collect the most relevant pages — complementing BM25 and structure navigation.

No external graph DB required: the graph lives in-memory as adjacency lists
and is serialised to JSON alongside the other indexes.
"""

import json
import logging
import re
from collections import defaultdict
from typing import Optional

from .llm import llm_completion
from .utils import extract_json

logger = logging.getLogger(__name__)

# ── Entity extraction patterns (regex, zero LLM) ────────────────────────────

_COMPANY_RE = re.compile(
    r'\b([A-Z][A-Za-z&.\' ]{2,40}(?:Inc|Corp|Co|Ltd|LLC|LP|plc|Group|Holdings|Company|Incorporated|Corporation))\b'
)

_CURRENCY_RE = re.compile(
    r'\$[\d,]+(?:\.\d+)?\s*(?:billion|million|thousand|B|M|K)?',
    re.IGNORECASE,
)

_YEAR_RE = re.compile(
    r'\b((?:FY|fiscal\s*year)?\s*20[0-2]\d)\b', re.IGNORECASE
)

_QUARTER_RE = re.compile(
    r'\b(Q[1-4]\s*20[0-2]\d|(?:first|second|third|fourth)\s+quarter\s+(?:of\s+)?20[0-2]\d)\b',
    re.IGNORECASE,
)

_METRIC_RE = re.compile(
    r'\b(revenue|net income|operating income|gross profit|EBITDA|EPS|'
    r'earnings per share|total assets|total liabilities|stockholders.? equity|'
    r'cash flow|capital expenditure|capex|depreciation|amortization|'
    r'cost of (?:goods sold|revenue|sales)|SG&A|R&D|'
    r'operating expenses?|interest expense|income tax|'
    r'dividends?|debt|long.term debt|short.term debt|'
    r'goodwill|inventory|accounts receivable|accounts payable|'
    r'free cash flow|working capital|book value|market cap(?:italisation)?)\b',
    re.IGNORECASE,
)

_SEGMENT_RE = re.compile(
    r'\b(segment|division|business unit|operating segment|reportable segment)\b',
    re.IGNORECASE,
)


# ── Graph data structure ────────────────────────────────────────────────────

class FinancialKnowledgeGraph:
    """Lightweight in-memory entity–relationship graph for a single document."""

    def __init__(self):
        self.entities: dict[str, dict] = {}      # id → {type, name, pages, ...}
        self.edges: list[dict] = []               # [{source, target, relation, pages}]
        self.adjacency: dict[str, list] = defaultdict(list)  # id → [edge_idx]
        self.entity_page_index: dict[int, list[str]] = defaultdict(list)  # page → [entity_ids]

    # ── build ────────────────────────────────────────────────────────────

    def add_entity(self, eid: str, etype: str, name: str, pages: list[int], **extra):
        if eid in self.entities:
            self.entities[eid]["pages"] = sorted(set(self.entities[eid]["pages"] + pages))
        else:
            self.entities[eid] = {"type": etype, "name": name, "pages": sorted(pages), **extra}
        for p in pages:
            if eid not in self.entity_page_index[p]:
                self.entity_page_index[p].append(eid)

    def add_edge(self, source: str, target: str, relation: str, pages: list[int] = None):
        idx = len(self.edges)
        self.edges.append({
            "source": source, "target": target,
            "relation": relation, "pages": pages or [],
        })
        self.adjacency[source].append(idx)
        self.adjacency[target].append(idx)

    # ── query helpers ────────────────────────────────────────────────────

    def find_entities(self, query: str, etype: str = None) -> list[dict]:
        """Find entities whose name fuzzy-matches the query string."""
        q = query.lower()
        hits = []
        for eid, ent in self.entities.items():
            if etype and ent["type"] != etype:
                continue
            if q in ent["name"].lower() or ent["name"].lower() in q:
                hits.append({"id": eid, **ent})
        return hits

    def neighbours(self, eid: str, relation: str = None, hops: int = 1) -> list[dict]:
        """Return entities reachable within *hops* edges."""
        visited = {eid}
        frontier = {eid}
        results = []
        for _ in range(hops):
            next_frontier = set()
            for nid in frontier:
                for edge_idx in self.adjacency.get(nid, []):
                    edge = self.edges[edge_idx]
                    if relation and edge["relation"] != relation:
                        continue
                    other = edge["target"] if edge["source"] == nid else edge["source"]
                    if other not in visited:
                        visited.add(other)
                        next_frontier.add(other)
                        results.append({
                            "entity": self.entities.get(other, {}),
                            "edge": edge,
                            "id": other,
                        })
            frontier = next_frontier
        return results

    def pages_for_entities(self, entity_ids: list[str]) -> list[int]:
        """Collect all pages associated with a set of entities + their edges."""
        pages = set()
        for eid in entity_ids:
            ent = self.entities.get(eid)
            if ent:
                pages.update(ent["pages"])
            for edge_idx in self.adjacency.get(eid, []):
                pages.update(self.edges[edge_idx].get("pages", []))
        return sorted(pages)

    # ── serialisation ────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "entities": self.entities,
            "edges": self.edges,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FinancialKnowledgeGraph":
        g = cls()
        for eid, ent in data.get("entities", {}).items():
            g.add_entity(eid, ent["type"], ent["name"], ent.get("pages", []))
        for edge in data.get("edges", []):
            g.add_edge(edge["source"], edge["target"], edge["relation"], edge.get("pages", []))
        return g

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "FinancialKnowledgeGraph":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def summary(self) -> str:
        type_counts = defaultdict(int)
        for ent in self.entities.values():
            type_counts[ent["type"]] += 1
        parts = [f"{cnt} {t}" for t, cnt in sorted(type_counts.items())]
        return f"{len(self.entities)} entities ({', '.join(parts)}), {len(self.edges)} edges"


# ── Graph construction from extraction result ───────────────────────────────

def _entity_id(etype: str, name: str) -> str:
    """Deterministic entity ID."""
    slug = re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')[:60]
    return f"{etype}:{slug}"


def build_knowledge_graph(
    extraction_result: dict,
    tree_structure: list = None,
    model: str = None,
) -> FinancialKnowledgeGraph:
    """
    Build a knowledge graph from an already-extracted document.

    Phase 1 (regex, instant):  extract entities from every page.
    Phase 2 (optional LLM):    enrich with cross-entity relationships.
    """
    graph = FinancialKnowledgeGraph()

    # ── Phase 1: regex entity extraction per page ────────────────────────
    for page in extraction_result.get("pages", []):
        pnum = page["page_num"]
        text = page.get("text", "")

        # Companies
        for m in _COMPANY_RE.finditer(text):
            name = m.group(1).strip()
            eid = _entity_id("company", name)
            graph.add_entity(eid, "company", name, [pnum])

        # Financial metrics
        for m in _METRIC_RE.finditer(text):
            name = m.group(1).strip()
            eid = _entity_id("metric", name)
            graph.add_entity(eid, "metric", name, [pnum])

        # Time periods
        for m in _YEAR_RE.finditer(text):
            name = m.group(1).strip()
            eid = _entity_id("period", name)
            graph.add_entity(eid, "period", name, [pnum])
        for m in _QUARTER_RE.finditer(text):
            name = m.group(1).strip()
            eid = _entity_id("period", name)
            graph.add_entity(eid, "period", name, [pnum])

        # Currency amounts (link to co-occurring metrics)
        amounts = _CURRENCY_RE.findall(text)
        if amounts:
            eid = _entity_id("amount", f"page_{pnum}_amounts")
            graph.add_entity(eid, "amount", "; ".join(amounts[:10]), [pnum])

        # Tables → table entities
        for tbl in page.get("tables", []):
            tid = tbl.get("table_id", f"p{pnum}_t?")
            eid = _entity_id("table", tid)
            headers_str = ", ".join(tbl.get("headers", [])[:6])
            graph.add_entity(eid, "table", headers_str or tid, [pnum])

    # ── Build edges: co-occurrence on same page ──────────────────────────
    for pnum, entity_ids in graph.entity_page_index.items():
        metrics_on_page = [e for e in entity_ids if graph.entities[e]["type"] == "metric"]
        periods_on_page = [e for e in entity_ids if graph.entities[e]["type"] == "period"]
        tables_on_page = [e for e in entity_ids if graph.entities[e]["type"] == "table"]
        companies_on_page = [e for e in entity_ids if graph.entities[e]["type"] == "company"]

        # metric ↔ period
        for m_eid in metrics_on_page:
            for p_eid in periods_on_page:
                graph.add_edge(m_eid, p_eid, "in_period", [pnum])

        # metric ↔ table
        for m_eid in metrics_on_page:
            for t_eid in tables_on_page:
                graph.add_edge(m_eid, t_eid, "appears_in_table", [pnum])

        # company ↔ metric
        for c_eid in companies_on_page:
            for m_eid in metrics_on_page:
                graph.add_edge(c_eid, m_eid, "reports_metric", [pnum])

    # ── Integrate tree structure as section entities + edges ─────────────
    if tree_structure:
        _add_structure_entities(graph, tree_structure)

    # ── Phase 2 (optional): LLM enrichment ──────────────────────────────
    if model:
        _llm_enrich(graph, model)

    logger.info(f"Knowledge graph built: {graph.summary()}")
    return graph


def _add_structure_entities(graph: FinancialKnowledgeGraph, structure, parent_eid: str = None):
    """Walk the tree structure and add section nodes + containment edges."""
    items = structure if isinstance(structure, list) else [structure]
    for item in items:
        title = item.get("title", "")
        if not title:
            continue
        start = item.get("start_index", 0)
        end = item.get("end_index", start)
        pages = list(range(start, end + 1))
        eid = _entity_id("section", title)
        graph.add_entity(eid, "section", title, pages)

        if parent_eid:
            graph.add_edge(parent_eid, eid, "contains", pages)

        # Link section to metrics/tables that appear in its page range
        for p in pages:
            for other_eid in graph.entity_page_index.get(p, []):
                if other_eid != eid and graph.entities[other_eid]["type"] in ("metric", "table"):
                    graph.add_edge(eid, other_eid, "belongs_to_section", [p])

        if item.get("nodes"):
            _add_structure_entities(graph, item["nodes"], parent_eid=eid)


def _llm_enrich(graph: FinancialKnowledgeGraph, model: str):
    """Use LLM to discover non-obvious entity relationships."""
    # Summarise top entities for the LLM
    metrics = [e for e in graph.entities.values() if e["type"] == "metric"]
    sections = [e for e in graph.entities.values() if e["type"] == "section"]

    entity_summary = "Metrics: " + ", ".join(m["name"] for m in metrics[:20])
    entity_summary += "\nSections: " + ", ".join(s["name"] for s in sections[:15])

    prompt = f"""Given these entities extracted from a financial filing, identify up to 10 important
relationships that are NOT simple co-occurrence. For example, one metric being a component of another,
or a section containing the authoritative source for a metric.

{entity_summary}

Return ONLY JSON:
[{{"source": "<entity name>", "target": "<entity name>", "relation": "<relationship type>"}}]"""

    try:
        response = llm_completion(model=model, prompt=prompt, max_tokens=800)
        relations = extract_json(response)
        if isinstance(relations, list):
            for rel in relations[:10]:
                src_name = rel.get("source", "")
                tgt_name = rel.get("target", "")
                rtype = rel.get("relation", "related_to")
                # Find matching entity IDs
                src_hits = graph.find_entities(src_name)
                tgt_hits = graph.find_entities(tgt_name)
                if src_hits and tgt_hits:
                    graph.add_edge(src_hits[0]["id"], tgt_hits[0]["id"], rtype)
    except Exception as e:
        logger.warning(f"LLM enrichment failed (non-critical): {e}")


# ── Graph-based retrieval at query time ──────────────────────────────────────

def graph_retrieve(
    graph: FinancialKnowledgeGraph,
    question: str,
    model: str = None,
    top_k: int = 15,
) -> dict:
    """
    Use the knowledge graph to find relevant pages for a question.

    1. Regex-match question tokens to graph entities.
    2. Expand via 1-hop neighbours.
    3. Score pages by entity relevance density.

    Returns: {"pages": [...], "entities": [...], "reasoning": "..."}
    """
    # ── Step 1: match question to entities ───────────────────────────────
    matched_entities = []

    # Direct regex matching on question
    for m in _METRIC_RE.finditer(question):
        matched_entities.extend(graph.find_entities(m.group(1), etype="metric"))
    for m in _YEAR_RE.finditer(question):
        matched_entities.extend(graph.find_entities(m.group(1), etype="period"))
    for m in _QUARTER_RE.finditer(question):
        matched_entities.extend(graph.find_entities(m.group(1), etype="period"))

    # Keyword fallback: split question into tokens, match against entity names
    q_tokens = set(question.lower().split())
    for eid, ent in graph.entities.items():
        ent_tokens = set(ent["name"].lower().split())
        overlap = q_tokens & ent_tokens
        if len(overlap) >= 2 or (len(overlap) == 1 and len(ent_tokens) == 1):
            matched_entities.append({"id": eid, **ent})

    # Deduplicate
    seen = set()
    unique_matches = []
    for ent in matched_entities:
        if ent["id"] not in seen:
            seen.add(ent["id"])
            unique_matches.append(ent)
    matched_entities = unique_matches

    # ── Step 2: expand via 1-hop neighbours ──────────────────────────────
    expanded_ids = set(e["id"] for e in matched_entities)
    for ent in matched_entities:
        neighbours = graph.neighbours(ent["id"], hops=1)
        for nb in neighbours:
            expanded_ids.add(nb["id"])

    # ── Step 3: score pages ──────────────────────────────────────────────
    page_scores = defaultdict(float)
    for eid in expanded_ids:
        ent = graph.entities.get(eid, {})
        # Direct matches score higher than 1-hop neighbours
        weight = 5.0 if eid in {e["id"] for e in matched_entities} else 2.0
        for p in ent.get("pages", []):
            page_scores[p] += weight

    ranked = sorted(page_scores.keys(), key=lambda p: page_scores[p], reverse=True)

    return {
        "pages": ranked[:top_k],
        "page_scores": {p: page_scores[p] for p in ranked[:top_k]},
        "matched_entities": [{"id": e["id"], "name": e["name"], "type": e["type"]} for e in matched_entities[:10]],
        "total_entities_expanded": len(expanded_ids),
    }
