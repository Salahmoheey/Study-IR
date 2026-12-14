"""
CISI Dataset Parser
Parses CISI collection files (CISI.ALL, CISI.QRY, CISI.REL) into structured JSON formats.
"""

import os
import json
from typing import List, Dict, Any


def parse_cisi_documents(filepath: str) -> List[Dict[str, Any]]:
    """
    Parses CISI.ALL into a list of document dictionaries.
    
    Tags handled:
      .I: Document ID
      .T: Title
      .A: Author
      .W: Abstract / Content
      .B: Publication / Citation
      .K: Keywords
      .X: Cross References
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Documents file not found at: {filepath}")

    documents = []
    current_doc = None
    current_tag = None

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            stripped_line = line.strip()
            
            if stripped_line.startswith('.I'):
                if current_doc is not None:
                    # Clean up strings
                    doc_obj = {
                        "id": int(current_doc.get("id")),
                        "title": " ".join(current_doc.get("title", [])).strip(),
                        "author": " ".join(current_doc.get("author", [])).strip(),
                        "abstract": " ".join(current_doc.get("abstract", [])).strip(),
                        "publication": " ".join(current_doc.get("publication", [])).strip(),
                    }
                    documents.append(doc_obj)
                
                parts = stripped_line.split()
                doc_id = parts[1] if len(parts) > 1 else ""
                current_doc = {
                    "id": doc_id,
                    "title": [],
                    "author": [],
                    "abstract": [],
                    "publication": [],
                }
                current_tag = None
            elif stripped_line.startswith('.'):
                current_tag = stripped_line[:2]
            else:
                if current_doc is None:
                    continue
                if current_tag == '.T':
                    current_doc["title"].append(stripped_line)
                elif current_tag == '.A':
                    current_doc["author"].append(stripped_line)
                elif current_tag == '.W':
                    current_doc["abstract"].append(stripped_line)
                elif current_tag == '.B':
                    current_doc["publication"].append(stripped_line)

    if current_doc is not None:
        doc_obj = {
            "id": int(current_doc.get("id")),
            "title": " ".join(current_doc.get("title", [])).strip(),
            "author": " ".join(current_doc.get("author", [])).strip(),
            "abstract": " ".join(current_doc.get("abstract", [])).strip(),
            "publication": " ".join(current_doc.get("publication", [])).strip(),
        }
        documents.append(doc_obj)

    return documents


def parse_cisi_queries(filepath: str) -> List[Dict[str, Any]]:
    """
    Parses CISI.QRY into a list of query dictionaries.
    
    Tags handled:
      .I: Query ID
      .W: Query text / description
      .T: Query title (if present)
      .A: Author (if present)
      .B: Publication (if present)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Queries file not found at: {filepath}")

    queries = []
    current_query = None
    current_tag = None

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            stripped_line = line.strip()

            if stripped_line.startswith('.I'):
                if current_query is not None:
                    query_text = " ".join(current_query.get("query_lines", [])).strip()
                    queries.append({
                        "id": int(current_query.get("id")),
                        "query": query_text
                    })

                parts = stripped_line.split()
                query_id = parts[1] if len(parts) > 1 else ""
                current_query = {
                    "id": query_id,
                    "query_lines": []
                }
                current_tag = None
            elif stripped_line.startswith('.'):
                current_tag = stripped_line[:2]
            else:
                if current_query is None:
                    continue
                if current_tag in ('.W', '.T', '.A', '.B'):
                    current_query["query_lines"].append(stripped_line)

    if current_query is not None:
        query_text = " ".join(current_query.get("query_lines", [])).strip()
        queries.append({
            "id": int(current_query.get("id")),
            "query": query_text
        })

    return queries


def parse_cisi_relevance(filepath: str) -> Dict[str, List[int]]:
    """
    Parses CISI.REL into a dictionary mapping query_id (as string) to a list of relevant document IDs.
    Line format: <query_id> <doc_id> [relevance] [...]
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Relevance file not found at: {filepath}")

    relevance: Dict[str, List[int]] = {}

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    q_id = str(int(parts[0]))
                    doc_id = int(parts[1])
                    if q_id not in relevance:
                        relevance[q_id] = []
                    if doc_id not in relevance[q_id]:
                        relevance[q_id].append(doc_id)
                except ValueError:
                    continue

    return relevance


def run_parser(
    data_dir: str = os.path.join("data", "cisi"),
    doc_file: str = "CISI.ALL",
    query_file: str = "CISI.QRY",
    rel_file: str = "CISI.REL"
):
    """
    Executes parsing of CISI dataset files and writes JSON outputs to data_dir.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # Path resolution (check data_dir first, then archive fallback)
    def resolve_path(filename: str) -> str:
        primary = os.path.join(data_dir, filename)
        if os.path.exists(primary):
            return primary
        fallback = os.path.join("archive", filename)
        if os.path.exists(fallback):
            return fallback
        return primary

    doc_path = resolve_path(doc_file)
    qry_path = resolve_path(query_file)
    rel_path = resolve_path(rel_file)

    print(f"Parsing documents from {doc_path}...")
    documents = parse_cisi_documents(doc_path)
    doc_out = os.path.join(data_dir, "documents.json")
    with open(doc_out, 'w', encoding='utf-8') as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    print(f"-> Saved {len(documents)} documents to {doc_out}")

    print(f"Parsing queries from {qry_path}...")
    queries = parse_cisi_queries(qry_path)
    qry_out = os.path.join(data_dir, "queries.json")
    with open(qry_out, 'w', encoding='utf-8') as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)
    print(f"-> Saved {len(queries)} queries to {qry_out}")

    print(f"Parsing relevance judgments from {rel_path}...")
    relevance = parse_cisi_relevance(rel_path)
    rel_out = os.path.join(data_dir, "relevance.json")
    with open(rel_out, 'w', encoding='utf-8') as f:
        json.dump(relevance, f, indent=2, ensure_ascii=False)
    total_judgments = sum(len(docs) for docs in relevance.values())
    print(f"-> Saved relevance judgments for {len(relevance)} queries ({total_judgments} total pairs) to {rel_out}")

    print("Parsing completed successfully!")


if __name__ == "__main__":
    run_parser()
