"""
Loading the three document collections used by the project.

    cisi      1,460 papers + 76 judged queries   (benchmark for Steps 9-10)
    crawled   pages gathered by crawler.py        (Step 1, data/documents.json)
    lectures  the course PDFs, one document per page / slide

All collections use the same document schema:
    {id, title, text, url, [author], [source], [location]}
"""

import json
import os
from typing import Any, Dict, List, Tuple

CISI_DIR = os.path.join("data", "cisi")
CRAWLED_PATH = os.path.join("data", "documents.json")


def _read(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cisi() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[int]]]:
    docs = _read(os.path.join(CISI_DIR, "documents.json"))
    for d in docs:
        d["text"] = d.get("abstract", "")
        d.setdefault("url", "")
    return docs, _read(os.path.join(CISI_DIR, "queries.json")), _read(os.path.join(CISI_DIR, "relevance.json"))


def load_crawled() -> List[Dict[str, Any]]:
    if not os.path.exists(CRAWLED_PATH):
        return []
    docs = _read(CRAWLED_PATH)
    for d in docs:
        d.setdefault("author", "")
    return docs


def field_presets(docs: List[Dict[str, Any]]) -> Dict[str, Tuple[str, ...]]:
    """Field combinations that make sense for this collection (used by Step 10)."""
    has_author = any(d.get("author") for d in docs)
    presets = {"title only": ("title",), "text only": ("text",), "title + text": ("title", "text")}
    if has_author:
        presets["title + author + text"] = ("title", "author", "text")
    return presets
