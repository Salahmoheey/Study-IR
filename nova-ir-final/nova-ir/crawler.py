"""
Step 1 - Gather the document collection (Section 3: Web Crawling & Scraping).

Same method as the section notebook:
    requests.get(url)  ->  check the status code  ->  BeautifulSoup(r.content, 'html.parser')
    ->  select the container that holds the article links  ->  urljoin + drop duplicates / javascript: links
    ->  visit each link  ->  ' '.join(p.text.strip() for p in soup.find_all('p'))  ->  one document per page
and the "polite and robust" rules of the section:
    time.sleep(delay), try/except, status checks, robots.txt, skip bad links.

The result is saved to data/documents.json:  [{id, title, url, text, source, words}, ...]

CLI examples
    python crawler.py --preset pypi --max-pages 120
    python crawler.py --start https://bola.kompas.com/ --link-container "div.most__wrap" --max-pages 100
"""

import argparse
import json
import os
import re
import time
from collections import deque
from typing import Callable, Dict, List, Optional
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

OUTPUT_PATH = os.path.join("data", "documents.json")
USER_AGENT = "NovaIR-StudentCrawler/1.0 (university IR course project)"

# ----------------------------------------------------------------------------
# Presets (what to crawl and where the article text lives)
# ----------------------------------------------------------------------------
PYPI_PACKAGES = """
rank-bm25 whoosh pyserini nltk spacy gensim scikit-learn textblob beautifulsoup4 scrapy requests lxml
selenium elasticsearch opensearch-py sentence-transformers faiss-cpu annoy hnswlib rapidfuzz fuzzywuzzy
jellyfish stop-words stopwordsiso snowballstemmer pystemmer lemminflect langdetect langid textstat
rake-nltk yake keybert sumy pytextrank bertopic top2vec tomotopy lda pyldavis wordcloud transformers
tokenizers sentencepiece datasets evaluate pytrec-eval ir-datasets ir-measures pyterrier-t5 python-terrier
trectools rank-eval beir haystack-ai farm-haystack llama-index langchain chromadb qdrant-client weaviate-client
pinecone-client milvus pymilvus typesense meilisearch pysolr solrpy tantivy pyarrow pandas numpy scipy
networkx igraph python-igraph matplotlib seaborn plotly streamlit flask fastapi django scrapy-splash
mechanicalsoup mechanize requests-html httpx aiohttp urllib3 pyquery html5lib trafilatura newspaper3k
readability-lxml goose3 justext boilerpy3 feedparser crawlee scrapy-redis crawlab colly-py pattern3 polyglot
stanza flair allennlp fasttext fasttext-wheel glove-python-binary word2vec bpemb textacy cleantext
contractions unidecode ftfy emoji regex ahocorasick pyahocorasick marisa-trie datasketch simhash
mmh3 bitarray sortedcontainers lz4 zstandard pyroaring roaringbitmap bm25s retriv rank-llm colbert-ai
ragatouille sentence-splitter pysbd spello symspellpy textdistance python-levenshtein editdistance
sklearn-crfsuite seqeval conllu pytesseract easyocr pdfminer.six pypdf pymupdf python-docx python-pptx
openpyxl tika docx2txt textract unstructured nlpaug checklist lime shap umap-learn hdbscan
""".split()

PRESETS: Dict[str, Dict] = {
    "pypi": {
        "label": "PyPI - Python packages for search / NLP / scraping (seed list)",
        "start_urls": [f"https://pypi.org/project/{p}/" for p in PYPI_PACKAGES],
        "follow_links": False,
        "link_container": None, "link_pattern": None,
        "content_container": "div.project-description__content",
        "content_tags": ["p", "li", "h1", "h2", "h3"],
        "prepend": ["p.project-header__summary"],
        "title_suffix": " · PyPI",
    },
    "wikipedia": {
        "label": "Wikipedia - Information Retrieval topics (follows links)",
        "start_urls": ["https://en.wikipedia.org/wiki/Information_retrieval",
                       "https://en.wikipedia.org/wiki/Search_engine",
                       "https://en.wikipedia.org/wiki/Vector_space_model"],
        "follow_links": True,
        "link_container": "div#mw-content-text",
        "link_pattern": r"^https://en\.wikipedia\.org/wiki/[^:?#]+$",
        "content_container": "div#mw-content-text",
        "content_tags": ["p"], "prepend": [], "title_suffix": " - Wikipedia",
    },
    "kompas": {
        "label": "Kompas Bola - the news site used in the Section 3 notebook",
        "start_urls": ["https://bola.kompas.com/"],
        "follow_links": False,
        "link_container": "div.most__wrap", "link_pattern": r"/read/",
        "content_container": None, "content_tags": ["p"], "prepend": [], "title_suffix": "",
    },
}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
class _Robots:
    """robots.txt cache: 'Be polite' rule of Section 3."""

    def __init__(self, session: requests.Session):
        self.session, self.cache = session, {}

    def allowed(self, url: str) -> bool:
        p = urlparse(url)
        root = f"{p.scheme}://{p.netloc}"
        if root not in self.cache:
            rp = robotparser.RobotFileParser()
            try:
                r = self.session.get(root + "/robots.txt", timeout=8)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            self.cache[root] = rp
        return self.cache[root].can_fetch(USER_AGENT, url)


def extract_links(soup: BeautifulSoup, base_url: str, container: Optional[str],
                  pattern: Optional[str]) -> List[str]:
    """Links inside the container, made absolute (urljoin), http(s) only, no duplicates."""
    box = soup.select_one(container) if container else soup
    if box is None:
        return []
    links: List[str] = []
    for a in box.find_all("a", href=True):
        full, _ = urldefrag(urljoin(base_url, a["href"]))
        if not full.startswith("http") or full in links:          # skips javascript:, mailto:, duplicates
            continue
        if pattern and not re.search(pattern, full):
            continue
        links.append(full)
    return links


def extract_text(soup: BeautifulSoup, container: Optional[str], tags: List[str],
                 prepend: List[str]) -> str:
    """' '.join(text of the <p> tags inside the main container)  (Section 3, 'better approach')."""
    parts: List[str] = []
    for sel in prepend:
        node = soup.select_one(sel)
        if node:
            parts.append(node.text.strip())
    if container:                                   # a container was requested: never fall back to the whole page
        box = soup.select_one(container)
        nodes = box.find_all(tags) if box is not None else []
    else:
        nodes = soup.find_all(tags)
    parts += [t.text.strip() for t in nodes if t.text.strip()]
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def crawl(start_urls: List[str], max_pages: int = 120, delay: float = 1.0,
          follow_links: bool = False, link_container: Optional[str] = None,
          link_pattern: Optional[str] = None, content_container: Optional[str] = None,
          content_tags: Optional[List[str]] = None, prepend: Optional[List[str]] = None,
          title_suffix: str = "", min_words: int = 60, respect_robots: bool = True,
          output_path: Optional[str] = OUTPUT_PATH,
          progress: Optional[Callable[[int, int, str], None]] = None) -> List[Dict]:
    content_tags = content_tags or ["p"]
    prepend = prepend or []
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    robots = _Robots(session)

    queue, seen, docs, skipped = deque(start_urls), set(start_urls), [], 0
    while queue and len(docs) < max_pages:
        url = queue.popleft()
        if respect_robots and not robots.allowed(url):
            skipped += 1
            continue
        try:
            r = session.get(url, timeout=10)
            r.raise_for_status()                                   # stop on 404 / 403
            if "html" not in r.headers.get("Content-Type", ""):
                continue
            soup = BeautifulSoup(r.content, "html.parser")
        except Exception as e:                                     # skip bad links, keep crawling
            skipped += 1
            if progress:
                progress(len(docs), max_pages, f"skipped {url} ({type(e).__name__})")
            time.sleep(delay)
            continue

        text = extract_text(soup, content_container, content_tags, prepend)
        words = len(text.split())
        if words >= min_words:
            title = (soup.title.string or "").strip() if soup.title and soup.title.string else url
            if title_suffix and title.endswith(title_suffix):
                title = title[: -len(title_suffix)]
            docs.append({"id": len(docs) + 1, "title": title, "url": url, "text": text,
                         "source": urlparse(url).netloc, "words": words})
            if progress:
                progress(len(docs), max_pages, url)

        if follow_links:
            for link in extract_links(soup, url, link_container, link_pattern):
                if link not in seen:
                    seen.add(link)
                    queue.append(link)
        elif link_container and url in start_urls:                 # listing page -> article links
            for link in extract_links(soup, url, link_container, link_pattern):
                if link not in seen:
                    seen.add(link)
                    queue.append(link)
        time.sleep(delay)                                          # be polite

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(docs, f, ensure_ascii=False, indent=1)
    return docs


def crawl_preset(name: str, **overrides) -> List[Dict]:
    cfg = {k: v for k, v in PRESETS[name].items() if k != "label"}
    cfg.update(overrides)
    return crawl(**cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Crawl pages into data/documents.json")
    ap.add_argument("--preset", choices=list(PRESETS), help="ready-made configuration")
    ap.add_argument("--start", nargs="*", help="start URLs")
    ap.add_argument("--link-container", help="CSS selector of the box holding the article links")
    ap.add_argument("--link-pattern", help="regex the article links must match")
    ap.add_argument("--content-container", help="CSS selector of the article body")
    ap.add_argument("--follow", action="store_true", help="keep following links found in pages")
    ap.add_argument("--max-pages", type=int, default=120)
    ap.add_argument("--delay", type=float, default=1.0)
    a = ap.parse_args()
    log = lambda n, m, u: print(f"[{n}/{m}] {u}")
    if a.preset:
        docs = crawl_preset(a.preset, max_pages=a.max_pages, delay=a.delay, progress=log)
    else:
        docs = crawl(a.start or [], a.max_pages, a.delay, a.follow, a.link_container, a.link_pattern,
                     a.content_container, progress=log)
    print(f"Saved {len(docs)} pages to {OUTPUT_PATH}")
