"""
Generate evaluation graphs and metrics dashboard from evaluation results.

Produces:
  1. Confidence distribution (pie chart) per day and cumulative
  2. Latency trend line (day over day)
  3. Confidence by difficulty (stacked bar)
  4. Confidence by category (stacked bar)
  5. Single-doc vs Cross-doc latency comparison
  6. Channel usage distribution (single-doc only)
  7. Cumulative confidence rate trend line
  8. Key figures extraction rate

Usage:
    python evaluation/generate_graphs.py               # Generate all graphs
    python evaluation/generate_graphs.py --day 3        # Graphs up to day 3
    python evaluation/generate_graphs.py --format png   # PNG output (default)
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EVAL_DIR = os.path.join(ROOT, "evaluation")
RESULTS_PATH = os.path.join(EVAL_DIR, "results.json")
GRAPHS_DIR = os.path.join(EVAL_DIR, "graphs")


def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_all_graphs(results, up_to_day=None, fmt="png"):
    """Generate all evaluation graphs."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("ERROR: matplotlib is required. Install with: pip install matplotlib")
        sys.exit(1)

    os.makedirs(GRAPHS_DIR, exist_ok=True)

    runs = sorted(results.get("runs", []), key=lambda r: r["day"])
    if up_to_day:
        runs = [r for r in runs if r["day"] <= up_to_day]

    if not runs:
        print("No results found. Run evaluation first.")
        return

    # Color palette
    HIGH_COLOR = "#2ecc71"
    MED_COLOR = "#f1c40f"
    LOW_COLOR = "#e74c3c"
    UNK_COLOR = "#95a5a6"
    SINGLE_COLOR = "#3498db"
    CROSS_COLOR = "#e67e22"

    # ── 1. Cumulative Confidence Pie ─────────────────────────────────
    all_confs = []
    for r in runs:
        for sr in r.get("single_doc_results", []) + r.get("cross_doc_results", []):
            all_confs.append(sr.get("confidence", "unknown"))

    conf_counts = {
        "high": all_confs.count("high"),
        "medium": all_confs.count("medium"),
        "low": all_confs.count("low"),
        "unknown": all_confs.count("unknown"),
    }
    # Remove zero slices
    labels = [k for k, v in conf_counts.items() if v > 0]
    sizes = [conf_counts[k] for k in labels]
    colors_pie = [{"high": HIGH_COLOR, "medium": MED_COLOR, "low": LOW_COLOR, "unknown": UNK_COLOR}[l] for l in labels]

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors_pie, autopct="%1.0f%%",
        startangle=90, textprops={"fontsize": 12}
    )
    for at in autotexts:
        at.set_fontweight("bold")
    ax.set_title(f"Confidence Distribution — {len(all_confs)} Questions ({len(runs)} Days)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"01_confidence_pie.{fmt}"), dpi=150)
    plt.close()
    print(f"  [1/8] Confidence pie chart saved")

    # ── 2. Latency Trend per Day ─────────────────────────────────────
    days = [r["day"] for r in runs]
    avg_lats = [r["metrics"]["avg_latency_sec"] for r in runs]
    single_lats = [r["metrics"]["single_avg_latency"] for r in runs]
    cross_lats = [r["metrics"]["cross_avg_latency"] for r in runs]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(days, avg_lats, "o-", color="#2c3e50", linewidth=2, markersize=8, label="Overall Avg")
    ax.plot(days, single_lats, "s--", color=SINGLE_COLOR, linewidth=1.5, markersize=6, label="Single-Doc")
    ax.plot(days, cross_lats, "^--", color=CROSS_COLOR, linewidth=1.5, markersize=6, label="Cross-Doc")
    ax.set_xlabel("Day", fontsize=12)
    ax.set_ylabel("Avg Latency (seconds)", fontsize=12)
    ax.set_title("Query Latency Trend by Day", fontsize=13)
    ax.set_xticks(days)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"02_latency_trend.{fmt}"), dpi=150)
    plt.close()
    print(f"  [2/8] Latency trend saved")

    # ── 3. Confidence by Difficulty (Stacked Bar) ────────────────────
    diff_data = {"easy": {"high": 0, "medium": 0, "low": 0, "unknown": 0},
                 "medium": {"high": 0, "medium": 0, "low": 0, "unknown": 0},
                 "hard": {"high": 0, "medium": 0, "low": 0, "unknown": 0}}
    for r in runs:
        for sr in r.get("single_doc_results", []) + r.get("cross_doc_results", []):
            diff = sr.get("difficulty", "unknown")
            conf = sr.get("confidence", "unknown")
            if diff in diff_data:
                diff_data[diff][conf] = diff_data[diff].get(conf, 0) + 1

    diffs = ["easy", "medium", "hard"]
    highs = [diff_data[d]["high"] for d in diffs]
    mediums = [diff_data[d]["medium"] for d in diffs]
    lows = [diff_data[d]["low"] for d in diffs]
    unknowns = [diff_data[d]["unknown"] for d in diffs]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(diffs))
    w = 0.6
    ax.bar(x, highs, w, label="High", color=HIGH_COLOR)
    ax.bar(x, mediums, w, bottom=highs, label="Medium", color=MED_COLOR)
    bottoms2 = [h + m for h, m in zip(highs, mediums)]
    ax.bar(x, lows, w, bottom=bottoms2, label="Low", color=LOW_COLOR)
    bottoms3 = [b + l for b, l in zip(bottoms2, lows)]
    ax.bar(x, unknowns, w, bottom=bottoms3, label="Unknown", color=UNK_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in diffs], fontsize=12)
    ax.set_ylabel("Number of Questions", fontsize=12)
    ax.set_title("Confidence by Question Difficulty", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"03_confidence_by_difficulty.{fmt}"), dpi=150)
    plt.close()
    print(f"  [3/8] Confidence by difficulty saved")

    # ── 4. Confidence by Category (Stacked Bar) ─────────────────────
    cat_data = {}
    for r in runs:
        for sr in r.get("single_doc_results", []) + r.get("cross_doc_results", []):
            cat = sr.get("category", "unknown")
            conf = sr.get("confidence", "unknown")
            if cat not in cat_data:
                cat_data[cat] = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
            cat_data[cat][conf] = cat_data[cat].get(conf, 0) + 1

    cats = sorted(cat_data.keys())
    highs_c = [cat_data[c]["high"] for c in cats]
    mediums_c = [cat_data[c]["medium"] for c in cats]
    lows_c = [cat_data[c]["low"] for c in cats]
    unknowns_c = [cat_data[c]["unknown"] for c in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(cats))
    w = 0.6
    ax.bar(x, highs_c, w, label="High", color=HIGH_COLOR)
    ax.bar(x, mediums_c, w, bottom=highs_c, label="Medium", color=MED_COLOR)
    bottoms2 = [h + m for h, m in zip(highs_c, mediums_c)]
    ax.bar(x, lows_c, w, bottom=bottoms2, label="Low", color=LOW_COLOR)
    bottoms3 = [b + l for b, l in zip(bottoms2, lows_c)]
    ax.bar(x, unknowns_c, w, bottom=bottoms3, label="Unknown", color=UNK_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in cats], fontsize=10, rotation=30, ha="right")
    ax.set_ylabel("Number of Questions", fontsize=12)
    ax.set_title("Confidence by Question Category", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"04_confidence_by_category.{fmt}"), dpi=150)
    plt.close()
    print(f"  [4/8] Confidence by category saved")

    # ── 5. Single vs Cross-Doc Latency Box Plot ──────────────────────
    single_all_lat = []
    cross_all_lat = []
    for r in runs:
        for sr in r.get("single_doc_results", []):
            single_all_lat.append(sr["latency_sec"])
        for cr in r.get("cross_doc_results", []):
            cross_all_lat.append(cr["latency_sec"])

    fig, ax = plt.subplots(figsize=(7, 5))
    bp = ax.boxplot(
        [single_all_lat, cross_all_lat],
        labels=["Single-Doc", "Cross-Doc"],
        patch_artist=True,
        widths=0.5,
    )
    bp["boxes"][0].set_facecolor(SINGLE_COLOR)
    bp["boxes"][1].set_facecolor(CROSS_COLOR)
    for b in bp["boxes"]:
        b.set_alpha(0.7)
    ax.set_ylabel("Latency (seconds)", fontsize=12)
    ax.set_title("Latency: Single-Doc vs Cross-Doc Queries", fontsize=13)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"05_latency_boxplot.{fmt}"), dpi=150)
    plt.close()
    print(f"  [5/8] Latency box plot saved")

    # ── 6. Channel Usage (Single-Doc Only) ───────────────────────────
    channel_hits = {"bm25": 0, "structure": 0, "table": 0, "graph": 0, "visual": 0}
    total_single = 0
    for r in runs:
        for sr in r.get("single_doc_results", []):
            det = sr.get("retrieval_details", {})
            total_single += 1
            if det.get("bm25_pages"):
                channel_hits["bm25"] += 1
            if det.get("structure_pages"):
                channel_hits["structure"] += 1
            if det.get("table_pages"):
                channel_hits["table"] += 1
            if det.get("graph_pages"):
                channel_hits["graph"] += 1
            if det.get("visual_pages"):
                channel_hits["visual"] += 1

    ch_names = ["BM25", "Structure\nNav", "Table\nSearch", "Graph\nRAG", "Visual\nMultimodal"]
    ch_vals = [channel_hits[k] for k in ["bm25", "structure", "table", "graph", "visual"]]
    ch_pcts = [v / total_single * 100 if total_single else 0 for v in ch_vals]
    ch_colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(ch_names, ch_pcts, color=ch_colors, width=0.6, edgecolor="white", linewidth=1.5)
    for bar, pct, cnt in zip(bars, ch_pcts, ch_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{pct:.0f}%\n({cnt})", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Hit Rate (%)", fontsize=12)
    ax.set_title(f"Retrieval Channel Activation Rate — {total_single} Single-Doc Queries", fontsize=13)
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"06_channel_usage.{fmt}"), dpi=150)
    plt.close()
    print(f"  [6/8] Channel usage chart saved")

    # ── 7. Cumulative Confidence Rate Trend ──────────────────────────
    cum_high = []
    cum_total = []
    running_high = 0
    running_total = 0
    for r in runs:
        for sr in r.get("single_doc_results", []) + r.get("cross_doc_results", []):
            running_total += 1
            if sr.get("confidence") == "high":
                running_high += 1
        cum_high.append(running_high)
        cum_total.append(running_total)

    cum_rates = [h / t * 100 if t else 0 for h, t in zip(cum_high, cum_total)]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(days, cum_rates, "o-", color="#27ae60", linewidth=2.5, markersize=8)
    ax.fill_between(days, cum_rates, alpha=0.15, color="#27ae60")
    ax.set_xlabel("Day", fontsize=12)
    ax.set_ylabel("Cumulative High-Confidence Rate (%)", fontsize=12)
    ax.set_title("High-Confidence Answer Rate Over Time", fontsize=13)
    ax.set_xticks(days)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    for d, rate in zip(days, cum_rates):
        ax.annotate(f"{rate:.0f}%", (d, rate), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"07_confidence_trend.{fmt}"), dpi=150)
    plt.close()
    print(f"  [7/8] Confidence trend saved")

    # ── 8. Daily Performance Dashboard (combined) ────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 8a: Confidence per day (stacked bar)
    ax = axes[0][0]
    day_highs = [r["metrics"]["confidence_high"] for r in runs]
    day_meds = [r["metrics"]["confidence_medium"] for r in runs]
    day_lows = [r["metrics"]["confidence_low"] for r in runs]
    ax.bar(days, day_highs, color=HIGH_COLOR, label="High")
    ax.bar(days, day_meds, bottom=day_highs, color=MED_COLOR, label="Medium")
    bottoms = [h + m for h, m in zip(day_highs, day_meds)]
    ax.bar(days, day_lows, bottom=bottoms, color=LOW_COLOR, label="Low")
    ax.set_xlabel("Day")
    ax.set_ylabel("Questions")
    ax.set_title("Confidence per Day")
    ax.set_xticks(days)
    ax.legend(fontsize=9)

    # 8b: Latency per day
    ax = axes[0][1]
    ax.bar(days, avg_lats, color="#34495e", alpha=0.8)
    ax.set_xlabel("Day")
    ax.set_ylabel("Avg Latency (s)")
    ax.set_title("Average Latency per Day")
    ax.set_xticks(days)
    ax.grid(True, axis="y", alpha=0.3)

    # 8c: Figures extraction rate per day
    ax = axes[1][0]
    fig_rates = [r["metrics"]["with_figures"] / r["metrics"]["total_questions"] * 100 for r in runs]
    ax.plot(days, fig_rates, "D-", color="#e67e22", linewidth=2, markersize=8)
    ax.fill_between(days, fig_rates, alpha=0.15, color="#e67e22")
    ax.set_xlabel("Day")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Key Figures Extraction Rate")
    ax.set_xticks(days)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    # 8d: Avg channels used per day (single-doc)
    ax = axes[1][1]
    ch_avgs = [r["metrics"]["avg_channels_used"] for r in runs]
    ax.bar(days, ch_avgs, color="#9b59b6", alpha=0.8)
    ax.set_xlabel("Day")
    ax.set_ylabel("Avg Channels")
    ax.set_title("Avg Retrieval Channels per Query (Single-Doc)")
    ax.set_xticks(days)
    ax.set_ylim(0, 5)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"PageIndexing RAG — Daily Evaluation Dashboard ({len(runs)} Days)", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, f"08_dashboard.{fmt}"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [8/8] Combined dashboard saved")

    print(f"\n  All graphs saved to: {GRAPHS_DIR}/")


def print_text_summary(results):
    """Print a text-based summary table for quick reference."""
    runs = sorted(results.get("runs", []), key=lambda r: r["day"])
    if not runs:
        print("No results yet.")
        return

    print(f"\n{'Day':<5} {'Date':<12} {'Avg Lat':<10} {'High':<6} {'Med':<6} {'Low':<6} {'Figures':<8} {'Channels':<10}")
    print("-" * 67)
    for r in runs:
        m = r["metrics"]
        print(f"{r['day']:<5} {r['date']:<12} {m['avg_latency_sec']:<10.1f} "
              f"{m['confidence_high']:<6} {m['confidence_medium']:<6} {m['confidence_low']:<6} "
              f"{m['with_figures']}/{m['total_questions']:<5} {m['avg_channels_used']:<10.1f}")

    # Cumulative
    s = results.get("summary", {})
    if s:
        print("-" * 67)
        print(f"{'TOTAL':<5} {'':<12} {s.get('overall_avg_latency', 0):<10.1f} "
              f"{s['overall_confidence']['high']:<6} {s['overall_confidence']['medium']:<6} "
              f"{s['overall_confidence']['low']:<6} "
              f"{s.get('with_key_figures', 0)}/{s.get('total_questions_run', 0):<5} {'':10}")
        print(f"\n  High-confidence rate: {s.get('confidence_rate_high', 0):.1f}%")
        print(f"  Key figures rate:    {s.get('figure_rate', 0):.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation graphs")
    parser.add_argument("--day", type=int, default=None, help="Generate graphs up to this day")
    parser.add_argument("--format", default="png", choices=["png", "svg", "pdf"], help="Output format")
    parser.add_argument("--text-only", action="store_true", help="Print text summary only, no graphs")
    args = parser.parse_args()

    results = load_results()

    print_text_summary(results)

    if not args.text_only:
        print(f"\n  Generating graphs (format={args.format})...")
        generate_all_graphs(results, up_to_day=args.day, fmt=args.format)


if __name__ == "__main__":
    main()
