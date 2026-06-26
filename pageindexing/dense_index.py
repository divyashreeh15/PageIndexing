"""
Dense embedding index using FAISS for semantic retrieval (Channel 4).

Uses sentence-transformers to embed page text into 384-dimensional vectors,
enabling semantic similarity search for queries that BM25 misses:
  - paraphrased or synonym-heavy questions
  - qualitative analyst-style queries ("How did operating margin change?")
  - conceptual matches across sections

Model: BAAI/bge-small-en-v1.5 (~24 MB, local, zero API cost, 384-dim, retrieval-optimised)
Index:  FAISS IndexFlatIP on L2-normalised vectors  →  inner product = cosine
        Exact brute-force; suitable for documents up to ~1 000 pages.

Storage layout (per document):
  {doc}_dense.json   — page_nums list + metadata
  {doc}_dense.faiss  — FAISS binary index (parallel to the JSON file)
"""

import json
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

_embedding_model = None

# BGE models benefit from a query prefix at search time (passages indexed without prefix)
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _get_embedding_model():
    """Lazy-load the sentence-transformer model (first call ~24 MB download)."""
    global _embedding_model
    if _embedding_model is None:
        import os
        from sentence_transformers import SentenceTransformer
        hf_token = os.getenv("HF_TOKEN")
        # Only pass token if it looks like a real HF token (not the README placeholder)
        kwargs = {}
        if hf_token and len(hf_token) > 20 and not hf_token.startswith("hf_your"):
            kwargs["token"] = hf_token
        _embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5", **kwargs)
    return _embedding_model


def _faiss_path(json_path: str) -> str:
    """Derive the parallel .faiss binary path from the .json metadata path."""
    return os.path.splitext(json_path)[0] + ".faiss"


class DenseIndex:
    """
    FAISS-backed dense vector index for page-level semantic retrieval.

    Vectors are L2-normalised so IndexFlatIP gives exact cosine similarity.
    Falls back to numpy dot-product if FAISS is unavailable at runtime.
    """

    def __init__(self):
        self.page_nums: list[int] = []
        self._index = None   # faiss.IndexFlatIP  OR  np.ndarray (fallback)
        self._dim: int = 0
        self._use_faiss: bool = False

    # ── Building ──────────────────────────────────────────────────────────

    def add_pages(self, pages: list[dict]):
        """
        Embed and index pages in batch.

        Args:
            pages: list of {"page_num": int, "text": str, "tables_md": str}
        """
        model = _get_embedding_model()

        texts, self.page_nums = [], []
        for p in pages:
            combined = p.get("text", "")
            if p.get("tables_md"):
                combined += "\n" + p["tables_md"]
            # Strip null bytes (present in some PDF extractions) and truncate
            combined = combined.replace("\x00", "")
            combined = combined[:1200].strip() or "(empty page)"
            texts.append(combined)
            self.page_nums.append(p["page_num"])

        embeddings = model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True,
            batch_size=64,
        )
        embeddings = np.array(embeddings, dtype=np.float32)
        self._dim = embeddings.shape[1]

        try:
            import faiss
            self._index = faiss.IndexFlatIP(self._dim)
            self._index.add(embeddings)
            self._use_faiss = True
            logger.info(
                f"Dense index (FAISS): {len(self.page_nums)} pages, dim={self._dim}"
            )
        except ImportError:
            # Graceful numpy fallback when faiss-cpu is not installed
            self._index = embeddings
            self._use_faiss = False
            logger.warning(
                "faiss-cpu not found — using numpy cosine similarity fallback."
            )

    # ── Searching ─────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Retrieve pages most semantically similar to *query*.

        Returns list of {"page_num": int, "score": float} sorted descending.
        """
        if self._index is None or not self.page_nums:
            return []

        model = _get_embedding_model()
        query_vec = np.array(
            model.encode([_BGE_QUERY_PREFIX + query], normalize_embeddings=True), dtype=np.float32
        )

        k = min(top_k, len(self.page_nums))

        if self._use_faiss:
            scores, indices = self._index.search(query_vec, k)
            results = [
                {"page_num": self.page_nums[int(idx)], "score": float(score)}
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
        else:
            # numpy fallback
            scores = (self._index @ query_vec.T).flatten()
            top_indices = np.argsort(scores)[::-1][:k]
            results = [
                {"page_num": self.page_nums[int(i)], "score": float(scores[i])}
                for i in top_indices
            ]

        return results

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str):
        """
        Save metadata to *path* (JSON) and the FAISS index to the parallel
        .faiss binary file.  numpy fallback embeddings are stored in the JSON.
        """
        faiss_file = _faiss_path(path)
        meta: dict = {"page_nums": self.page_nums, "dim": self._dim,
                      "use_faiss": self._use_faiss}

        if self._use_faiss:
            import faiss
            faiss.write_index(self._index, faiss_file)
            meta["faiss_path"] = faiss_file
        else:
            # Store embeddings inside the JSON (numpy fallback)
            meta["embeddings"] = self._index.tolist() if self._index is not None else []

        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        logger.info(f"Dense index saved: {path}" +
                    (f" + {faiss_file}" if self._use_faiss else " (numpy fallback)"))

    @classmethod
    def load(cls, path: str) -> "DenseIndex":
        """Load from the JSON metadata file (and parallel .faiss if present)."""
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        idx = cls()
        idx.page_nums = meta["page_nums"]
        idx._dim = meta.get("dim", 0)

        faiss_file = meta.get("faiss_path", _faiss_path(path))
        if meta.get("use_faiss", False) and os.path.isfile(faiss_file):
            try:
                import faiss
                idx._index = faiss.read_index(faiss_file)
                idx._use_faiss = True
            except ImportError:
                pass  # will fall through to numpy below

        if not idx._use_faiss and meta.get("embeddings"):
            idx._index = np.array(meta["embeddings"], dtype=np.float32)
            idx._use_faiss = False

        return idx


# ── Factory ───────────────────────────────────────────────────────────────────

def build_dense_index(extraction_result: dict) -> "DenseIndex":
    """
    Build a FAISS dense index from a table-extraction result dict.
    Each page is embedded as one vector: page text + table markdown combined.
    """
    pages = [
        {
            "page_num": page["page_num"],
            "text": page.get("text", ""),
            "tables_md": "\n".join(t["markdown"] for t in page.get("tables", [])),
        }
        for page in extraction_result.get("pages", [])
    ]

    index = DenseIndex()
    index.add_pages(pages)
    backend = "FAISS" if index._use_faiss else "numpy"
    print(f"  Dense index built ({backend}): {len(index.page_nums)} pages, dim={index._dim}")
    return index
