"""
Web fallback for Nova IR System.

Used when the lectures do not cover the question well enough (confidence below
the threshold). Uses DuckDuckGo through the `ddgs` package: free, no API key.
Fails soft: on any network error it returns an empty list instead of raising.
"""

import re
from html.parser import HTMLParser
from typing import Any, Dict, List


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "nav", "footer", "header", "aside", "noscript", "form"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0 and data.strip():
            self.parts.append(data.strip())


def fetch_page_text(url: str, max_chars: int = 3000, timeout: int = 6) -> str:
    """Best-effort plain text of a web page (empty string on failure)."""
    try:
        import requests

        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 NovaIR"})
        if resp.status_code != 200 or "text/html" not in resp.headers.get("Content-Type", ""):
            return ""
        parser = _TextExtractor()
        parser.feed(resp.text)
        text = re.sub(r"\s+", " ", " ".join(parser.parts))
        return text[:max_chars]
    except Exception:
        return ""


def web_search(query: str, max_results: int = 5, fetch_pages: int = 2) -> List[Dict[str, Any]]:
    """
    Returns [{title, url, snippet, content}], best first.
    `content` holds the page text for the first `fetch_pages` results.
    """
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []

    results = []
    for i, r in enumerate(raw):
        url = r.get("href") or r.get("url") or ""
        results.append({
            "title": r.get("title", ""),
            "url": url,
            "snippet": r.get("body", ""),
            "content": fetch_page_text(url) if (i < fetch_pages and url) else "",
        })
    return results
