"""Re-index all 5 evaluation documents with --graph --multimodal."""
import subprocess
import sys
import time

PDFS = [
    "documents/pdfs/SALESFORCE_2023_10K.pdf",
    "documents/pdfs/VERIZON_2015_10K.pdf",
    "documents/pdfs/VERIZON_2016_10K.pdf",
]

for pdf in PDFS:
    print(f"\n{'='*60}")
    print(f"  INDEXING: {pdf}")
    print(f"{'='*60}\n")
    start = time.time()
    result = subprocess.run(
        [sys.executable, "run.py", "index",
         "--pdf_path", pdf,
         "--graph",
         "--multimodal",
         "--vision-model", "openai/gpt-4o-mini"],
        cwd=r"C:\Users\I769637\Desktop\PageIndexing",
    )
    elapsed = time.time() - start
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n  → {status} in {elapsed:.1f}s")

print("\n\nAll documents re-indexed!")
