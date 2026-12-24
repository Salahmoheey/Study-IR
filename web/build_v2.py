"""Assemble the redesigned Nova IR with the exact evaluated index and PRF model.
Use the existing root index.html as the corpus snapshot so evaluation agrees.
To intentionally rebuild corpus data, run web/build.py, rerun ranking_v2/experiment.py,
and then run this script. No network access is used by this assembly.
"""
from pathlib import Path
import json
import re
import argparse

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=ROOT / "index.html",
                    help="Existing standalone page containing the exported corpus JSON")
parser.add_argument("--output", type=Path, default=ROOT / "index.html")
args = parser.parse_args()
source = args.source.read_text(encoding="utf-8")
match = re.search(r'<script\b[^>]*\bid=["\']data["\'][^>]*>(.*?)</script\s*>',source,re.S|re.I)
if not match:
    raise ValueError("No exported data script found in source")
data = json.loads(match.group(1))
if not all(k in data for k in ("web", "cisi", "benchmark")):
    raise ValueError("Missing corpus or benchmark data")
data["hybridEvaluation"] = json.loads((ROOT/"ranking_v2/evaluation.json").read_text(encoding="utf-8"))
payload = json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
template = (ROOT/"web/template_v2.html").read_text(encoding="utf-8")
scorer = (ROOT/"ranking_v2/rank_feedback.js").read_text(encoding="utf-8")
if template.count("/*__CORPUS__*/") != 1 or template.count("/*__FEEDBACK_SCORER__*/") != 1:
    raise ValueError("Expected exactly one corpus and feedback scorer placeholder")
page = template.replace("/*__CORPUS__*/",payload).replace("/*__FEEDBACK_SCORER__*/",scorer)
args.output.write_text(page, encoding="utf-8")
print(f"Built {args.output} ({args.output.stat().st_size:,} bytes)")
