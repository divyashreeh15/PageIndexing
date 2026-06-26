"""Generate page summaries for 3M_2022_10K only."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pageindexing.page_summaries import generate_page_summaries, save_summaries

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
doc_name = "3M_2022_10K"
tables_path = os.path.join(RESULTS_DIR, f"{doc_name}_tables.json")
summary_path = os.path.join(RESULTS_DIR, f"{doc_name}_summaries.json")

extraction = json.load(open(tables_path, encoding="utf-8"))
print(f"Pages in document: {len(extraction.get('pages', []))}")

summaries = generate_page_summaries(extraction, model="gemini/gemini-2.5-flash", batch_size=20)
print(f"\nGenerated {len(summaries)} summaries")
if summaries:
    save_summaries(summaries, summary_path)
    # Show samples around GT pages 24-26
    print("\nSamples around GT pages:")
    for p in range(19, 32):
        s = summaries.get(p, "(no summary)")
        print(f"  p{p}: {s}")
