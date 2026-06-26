"""Analyze which fusion channels actually contributed to finding answer pages.

Includes paper-aligned metrics:
- Per-channel hit rate analysis
- Ablation: impact of removing each channel
- Per-complexity breakdown (multi_hop, single_hop, summary)
"""
import json

with open("evaluation/results.json") as f:
    data = json.load(f)

for run in data["runs"]:
    day = run["day"]
    all_results = run["single_doc_results"] + run.get("cross_doc_results", [])
    
    print(f"\n{'='*60}")
    print(f"  DAY {day} — CHANNEL CONTRIBUTION ANALYSIS")
    print(f"{'='*60}\n")
    
    hits = {"BM25": 0, "Structure": 0, "Tables": 0, "Graph": 0}
    unique_wins = {"BM25": 0, "Structure": 0, "Tables": 0, "Graph": 0}
    total = len(all_results)
    
    # Per-complexity tracking
    complexity_hits = {}
    
    for r in all_results:
        rd = r.get("retrieval_details", {})
        src = set(r.get("source_pages", []))
        comp = r.get("complexity", "unknown")
        
        bm25 = set(rd.get("bm25_pages", []))
        struct = set(rd.get("structure_pages", []))
        tables = set(rd.get("table_pages", []))
        graph = set(rd.get("graph_pages", []))
        
        bm25_hit = bool(src & bm25)
        struct_hit = bool(src & struct)
        table_hit = bool(src & tables)
        graph_hit = bool(src & graph)
        
        if bm25_hit: hits["BM25"] += 1
        if struct_hit: hits["Structure"] += 1
        if table_hit: hits["Tables"] += 1
        if graph_hit: hits["Graph"] += 1
        
        # Track per-complexity hits
        if comp not in complexity_hits:
            complexity_hits[comp] = {"total": 0, "BM25": 0, "Structure": 0, "Tables": 0}
        complexity_hits[comp]["total"] += 1
        if bm25_hit: complexity_hits[comp]["BM25"] += 1
        if struct_hit: complexity_hits[comp]["Structure"] += 1
        if table_hit: complexity_hits[comp]["Tables"] += 1
        
        # Unique: answer page found ONLY by this channel
        only_bm25 = bm25 - struct - tables - graph
        only_struct = struct - bm25 - tables - graph
        only_tables = tables - bm25 - struct - graph
        only_graph = graph - bm25 - struct - tables
        
        markers = []
        if src & only_bm25:
            unique_wins["BM25"] += 1
            markers.append("BM25*")
        if src & only_struct:
            unique_wins["Structure"] += 1
            markers.append("Struct*")
        if src & only_tables:
            unique_wins["Tables"] += 1
            markers.append("Table*")
        if src & only_graph:
            unique_wins["Graph"] += 1
            markers.append("Graph*")
        
        status = "HIT" if any([bm25_hit, struct_hit, table_hit, graph_hit]) else "MISS"
        ch_list = []
        if bm25_hit: ch_list.append("BM25")
        if struct_hit: ch_list.append("Struct")
        if table_hit: ch_list.append("Tables")
        if graph_hit: ch_list.append("Graph")
        
        unique_note = f"  UNIQUE: {', '.join(markers)}" if markers else ""
        pages_str = str(sorted(src))
        print(f"  {r['id']} [{r.get('confidence','?'):6s}] [{comp:10s}] pages={pages_str:20s} found by: {', '.join(ch_list) or 'NONE'}{unique_note}")
    
    print(f"\n  --- Answer Page Hit Rate ---")
    for ch, count in hits.items():
        pct = 100 * count / total if total else 0
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"  {ch:12s}: {count:2d}/{total} ({pct:5.1f}%) {bar}")
    
    print(f"\n  --- Unique Contributions (only that channel found the answer) ---")
    for ch, count in unique_wins.items():
        pct = 100 * count / total if total else 0
        print(f"  {ch:12s}: {count:2d}/{total} ({pct:5.1f}%)")
    
    # Per-complexity channel hit rates
    print(f"\n  --- Hit Rate by Complexity (Paper §3.1.2) ---")
    for comp in ["single_hop", "multi_hop", "summary"]:
        if comp in complexity_hits:
            c = complexity_hits[comp]
            t = c["total"]
            print(f"  {comp:12s} (n={t}): BM25={c['BM25']}/{t}, Structure={c['Structure']}/{t}, Tables={c['Tables']}/{t}")
    
    # Overlap analysis
    print(f"\n  --- Ablation: Would removing a channel lose answers? ---")
    for skip_ch in ["BM25", "Structure", "Tables", "Graph"]:
        lost = 0
        for r in all_results:
            rd = r.get("retrieval_details", {})
            src = set(r.get("source_pages", []))
            channels = {
                "BM25": set(rd.get("bm25_pages", [])),
                "Structure": set(rd.get("structure_pages", [])),
                "Tables": set(rd.get("table_pages", [])),
                "Graph": set(rd.get("graph_pages", [])),
            }
            other_pages = set()
            for name, pages in channels.items():
                if name != skip_ch:
                    other_pages |= pages
            if (src & channels[skip_ch]) and not (src & other_pages):
                lost += 1
        print(f"  Without {skip_ch:12s}: {lost} answers LOST" if lost else f"  Without {skip_ch:12s}: no answers lost (redundant for answer pages)")
    
    # Channel overlap matrix
    print(f"\n  --- Channel Agreement (pages found by both) ---")
    ch_names = ["BM25", "Structure", "Tables"]
    for i, ch_a in enumerate(ch_names):
        for ch_b in ch_names[i+1:]:
            both = 0
            for r in all_results:
                rd = r.get("retrieval_details", {})
                src = set(r.get("source_pages", []))
                a_pages = set(rd.get(f"{ch_a.lower()}_pages", []))
                b_pages = set(rd.get(f"{ch_b.lower()}_pages", []))
                if (src & a_pages) and (src & b_pages):
                    both += 1
            print(f"  {ch_a:12s} ∩ {ch_b:12s}: {both}/{total} agree on answer pages")
