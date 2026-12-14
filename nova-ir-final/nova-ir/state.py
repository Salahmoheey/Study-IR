"""Cached data / engine loading and the shared engine configuration for the UI."""

import os
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from collections_io import CRAWLED_PATH, field_presets, load_cisi, load_crawled
from ir_engine import BM25Engine, TFIDFEngine
from lecture_loader import list_material_files, load_materials
from lecture_search import LectureSearch
from preprocessing import Preprocessor

MATERIALS_DIR = "materials"
COLLECTIONS = {
    "crawled": "🌐 Crawled web pages",
    "cisi": "🧪 CISI papers (benchmark)",
    "lectures": "📚 Course lectures",
}
DEFAULT_CFG = {"stemmer": "porter", "stops": True, "alnum": True, "fields_name": "title + author + text", "k1": 1.5, "b": 0.75}


# ------------------------------------------------------------------ config -----
def get_cfg() -> Dict[str, Any]:
    if "engine_cfg" not in st.session_state:
        st.session_state["engine_cfg"] = dict(DEFAULT_CFG)
    return st.session_state["engine_cfg"]


def set_cfg(**kw) -> None:
    get_cfg().update(kw)


# ------------------------------------------------------------ collections -----
@st.cache_resource(show_spinner="Loading CISI collection…")
def cisi_data():
    return load_cisi()


def _crawled_sig() -> float:
    return os.path.getmtime(CRAWLED_PATH) if os.path.exists(CRAWLED_PATH) else 0.0


@st.cache_resource(show_spinner="Loading crawled pages…")
def _crawled(sig: float):
    return load_crawled()


def crawled_docs() -> List[Dict[str, Any]]:
    return _crawled(_crawled_sig())


def materials_signature() -> tuple:
    sig = []
    for p in list_material_files(MATERIALS_DIR):
        s = os.stat(p)
        sig.append((os.path.basename(p), s.st_size, int(s.st_mtime)))
    return tuple(sig)


@st.cache_resource(show_spinner="Reading and indexing the lectures (first run can take a moment)…")
def _lectures(sig: tuple):
    chunks, errors = load_materials(MATERIALS_DIR)
    return LectureSearch(chunks), errors, chunks


def lecture_search() -> Tuple[LectureSearch, Dict[str, str], List[Dict[str, Any]]]:
    return _lectures(materials_signature())


def collection_docs(key: str) -> List[Dict[str, Any]]:
    if key == "cisi":
        return cisi_data()[0]
    if key == "crawled":
        return crawled_docs()
    ls, _, _ = lecture_search()
    return ls.docs


def collection_sig(key: str):
    return {"cisi": 0, "crawled": _crawled_sig(), "lectures": materials_signature()}[key]


# ----------------------------------------------------------------- engines -----
@st.cache_resource(show_spinner="Building the index…", max_entries=24)
def _engine(key: str, sig, model: str, stemmer: str, stops: bool, alnum: bool, fields: tuple, k1: float, b: float):
    docs = collection_docs(key)
    pre = Preprocessor(stemmer, stops, alnum)
    if model == "TF-IDF":
        return TFIDFEngine(docs, pre, fields)
    return BM25Engine(docs, pre, fields, k1=k1, b=b)


def get_engine(key: str, model: str, cfg: Optional[Dict[str, Any]] = None):
    cfg = cfg or get_cfg()
    docs = collection_docs(key)
    presets = field_presets(docs)
    fields = presets.get(cfg["fields_name"]) or presets.get("title + text") or ("text",)
    return _engine(key, collection_sig(key), model, cfg["stemmer"], cfg["stops"], cfg.get("alnum", True), fields,
                   float(cfg.get("k1", 1.5)), float(cfg.get("b", 0.75)))
