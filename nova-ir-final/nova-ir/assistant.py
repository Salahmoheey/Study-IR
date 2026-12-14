"""
The course assistant: lectures first, web as fallback.

    question
       |  (optional, needs an LLM) rewrite into a standalone English search query
       v
    search the lectures -> best confidence
       |
       +-- confidence >= threshold --> answer FROM THE LECTURES (+ file, page, download)
       +-- confidence <  threshold --> "not in the lectures" -> WEB SEARCH -> answer from the web
"""

import re
from typing import Any, Dict, List, Optional

from chatbot import LECTURE_SYSTEM, REWRITE_SYSTEM, WEB_SYSTEM, LLMClient
from lecture_search import LectureSearch
from web_search import web_search

DEFAULT_THRESHOLD = 0.35          # chosen with calibrate_threshold.py (97% accuracy on 71 questions)
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text))


def rewrite_query(question: str, history: List[Dict[str, str]], llm: Optional[LLMClient]) -> str:
    """Arabic or follow-up question -> standalone English query (only if an LLM is connected)."""
    if not (is_arabic(question) or history) or llm is None or not llm.available:
        return question
    try:
        convo = history[-4:] + [{"role": "user", "content": question}]
        text = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in convo)
        out = llm.generate(REWRITE_SYSTEM, [{"role": "user", "content": text}], max_tokens=60)
        return out.strip().strip('"') or question
    except Exception:
        return question


def _lecture_context(ls: LectureSearch, hits: List[Dict[str, Any]], max_hits: int = 3) -> str:
    seen, blocks = set(), []
    for hit in hits[:max_hits]:
        for c in ls.context(hit["id"], window=1):
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            blocks.append(f"[{c['source']}, {c['location']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def _web_context(results: List[Dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(f"[{r['title']}]({r['url']})\n{r['content'] or r['snippet']}" for r in results)


def answer_question(question: str, ls: LectureSearch, llm: Optional[LLMClient] = None,
                    history: Optional[List[Dict[str, str]]] = None,
                    threshold: float = DEFAULT_THRESHOLD, top_k: int = 5,
                    force_route: Optional[str] = None) -> Dict[str, Any]:
    """
    Returns: route ("lectures"|"web"), confidence, threshold, search_query, hits,
             web_results, answer (None without an LLM), llm_error.
    """
    history = history or []
    search_query = rewrite_query(question, history, llm)
    hits = ls.search(search_query, top_k=top_k)
    confidence = hits[0]["confidence"] if hits else 0.0

    route = force_route if force_route in ("lectures", "web") else (
        "lectures" if hits and confidence >= threshold else "web")
    result: Dict[str, Any] = {
        "route": route, "confidence": confidence, "threshold": threshold,
        "search_query": search_query, "hits": hits, "web_results": [],
        "answer": None, "llm_error": None,
    }
    if route == "web":
        result["web_results"] = web_search(search_query, max_results=5)
    if llm is None or not llm.available:
        return result

    if route == "lectures":
        if not hits:
            return result
        system = LECTURE_SYSTEM
        user = f"Lecture excerpts:\n\n{_lecture_context(ls, hits)}\n\nQuestion: {question}"
    else:
        if not result["web_results"]:
            return result
        system = WEB_SYSTEM
        user = f"Web results:\n\n{_web_context(result['web_results'])}\n\nQuestion: {question}"
    try:
        result["answer"] = llm.generate(system, history[-6:] + [{"role": "user", "content": user}])
    except Exception as e:
        result["llm_error"] = f"{type(e).__name__}: {e}"
    return result
