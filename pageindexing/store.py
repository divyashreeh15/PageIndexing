"""
MongoDB storage layer for PageIndexing.

Stores parsed document data (tree structure, table extractions, BM25 indexes)
so uploaded PDFs are cached and survive server restarts.

Collections:
  documents  — one doc per indexed PDF, containing:
      name, pdf_filename, structure, extraction, bm25_data,
      total_pages, total_tables, total_terms, tree_nodes,
      created_at, updated_at
"""

import os
import json
from datetime import datetime, timezone
from typing import Optional

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure
    _HAS_PYMONGO = True
except ImportError:
    _HAS_PYMONGO = False

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.environ.get("MONGO_DB", "FinanceTreeDB")
MONGO_COLLECTION = os.environ.get("MONGO_COLLECTION", "TreeCollections")

_client: Optional[MongoClient] = None
_db = None


def get_db():
    """Lazy-connect to MongoDB, return the database handle."""
    global _client, _db
    if _db is not None:
        return _db
    _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    # Verify connection
    _client.admin.command("ping")
    _db = _client[MONGO_DB]
    # Ensure unique index on document name
    _db[MONGO_COLLECTION].create_index("name", unique=True)
    return _db


def is_available() -> bool:
    """Check if MongoDB is reachable."""
    if not _HAS_PYMONGO:
        return False
    try:
        get_db()
        return True
    except Exception:
        return False


def save_document(name: str, pdf_filename: str, structure: dict,
                  extraction: dict, bm25_data: dict,
                  total_pages: int, total_tables: int,
                  total_terms: int, tree_nodes: int):
    """Upsert a fully-indexed document into MongoDB."""
    db = get_db()
    now = datetime.now(timezone.utc)
    db[MONGO_COLLECTION].update_one(
        {"name": name},
        {"$set": {
            "name": name,
            "pdf_filename": pdf_filename,
            "structure": structure,
            "extraction": extraction,
            "bm25_data": bm25_data,
            "total_pages": total_pages,
            "total_tables": total_tables,
            "total_terms": total_terms,
            "tree_nodes": tree_nodes,
            "updated_at": now,
        }, "$setOnInsert": {"created_at": now}},
        upsert=True,
    )


def load_document(name: str) -> Optional[dict]:
    """Load a cached document by name. Returns None if not found."""
    db = get_db()
    return db[MONGO_COLLECTION].find_one({"name": name}, {"_id": 0})


def list_documents() -> list:
    """Return summary list of all cached documents."""
    db = get_db()
    return list(db[MONGO_COLLECTION].find(
        {},
        {"_id": 0, "name": 1, "pdf_filename": 1,
         "total_pages": 1, "total_tables": 1,
         "total_terms": 1, "tree_nodes": 1,
         "created_at": 1},
    ).sort("name", 1))


def delete_document(name: str) -> bool:
    """Delete a cached document. Returns True if it existed."""
    db = get_db()
    r = db.documents.delete_one({"name": name})
    return r.deleted_count > 0


def document_exists(name: str) -> bool:
    """Check whether a document is already cached."""
    db = get_db()
    return db.documents.count_documents({"name": name}, limit=1) > 0
