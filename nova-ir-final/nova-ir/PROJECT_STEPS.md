# الـ 10 خطوات المطلوبة ← الكود ← السكشن

| # | الخطوة | الكود | بيتبع |
|---|--------|-------|-------|
| 1 | Gather documents (requests + BeautifulSoup، 100+ صفحة، documents.json) | `crawler.py` · صفحة **Crawl the web** | Section 3 |
| 2 | Preprocess (tokenize · normalize · stop words · stemming) | `preprocessing.py` | Sections 1-2 |
| 3 | Inverted index `term → {doc: tf}` | `inverted_index.py` (`InvertedIndex`) | Section 6 (+5 للـ matrix) |
| 4 | Document vectors `w = (1+log tf)·log(N/df)` | `ir_engine.py` (`TFIDFEngine`) | Section 7 |
| 5 | Process the query (نفس الـ preprocessing ← TF-IDF vector) | `TFIDFEngine.query_vector` | Sections 2, 7 |
| 6 | Cosine similarity (BM25 = bonus) | `TFIDFEngine.score_all` · `BM25Engine` | Section 7 |
| 7 | Rank by decreasing score | `BaseEngine.rank` | Section 7 |
| 8 | Top X: rank · score · title · URL · snippet | `BaseEngine.search` · `make_snippet` | Section 7 |
| 9 | Evaluate (P · R · P@k · MAP · MRR) | `evaluator.py` | Lecture 7 |
| 10 | Optimize (3+ settings) | `optimizer.py` | Section 2 (stemmers) |

## نقاط اتبعت فيها السكاشن حرفياً (واتأكدت بـ tests)

- **log base 10**: `1 + log10(tf)` و `log10(N/df)`.
- **الـ index**: بيتبني من (term, docID) pairs ← sort ← merge، والـ postings قوايم مرتبة، والـ merge بـ two-pointer، وسلسلة AND بتبدأ بأصغر df.
- أمثلة محلولة بتتطابق في `tests/test_course_examples.py`:
  Section 7 Example 1 (0.746 / 0.392 / 0.301) · Example 5 (cosine 0.828 / 0.640 / 0.044 وأطوال الـ vectors 0.536 / 0.602 / 0.789 / 0.806) · Sky collection (0.982 / 0.674 / 0.653)
  Section 5/6: recipes + Max/Jen (13 pairs ← 8 terms) · Lecture 7: AP = 0.67.
- **الـ preprocessing**: `word_tokenize` ← lowercase ← stop words (NLTK) ← Porter. وSnowball / Lancaster / WordNet lemmatizer للمقارنة في الخطوة 10.
- **AP** حسب المحاضرة: `(1/r) Σ P@k · rel(k)`.

## قرارات خرجت فيها عن الوصفة (موثّقة وفي الواجهة)

| القرار | السبب | الأثر |
|---|---|---|
| `isalnum()` بدل `isalpha()` | `isalpha` بتشيل `bm25` و`python3` | على CISI الفرق ضئيل جداً لصالح `isalpha` (TF-IDF: 0.1903 مقابل 0.1897، BM25: 0.2297 مقابل 0.2287)، لكن على الصفحات التقنية المتجمعة `isalnum` بيحافظ على مصطلحات زي bm25. بيتقارن في الخطوة 10 وممكن يتقفل من Search ← Preprocessing |
| BM25 بيعدّ تكرار كلمات الـ query | ده التعريف القياسي (qtf) | MAP من 0.176 لـ 0.229 |
| confidence = cosine × coverage | cosine لوحده مش بيفرّق السؤال البعيد (AUC 0.85)، مع coverage بقى 0.996 | بتتعاير بـ `calibrate_threshold.py` |
| OCR لصفحات المحاضرات اللي صور | 60 سلايد (خصوصاً محاضرتي 07 و08) مفيهاش text | بيتخزّن في `materials/.ocr_cache` |

## الأرقام

**CISI (76 query)، k = 10**

| | P@10 | R@10 | MAP | MRR |
|---|---|---|---|---|
| TF-IDF + cosine | 0.3039 | 0.1163 | 0.1897 | 0.5747 |
| BM25 (bonus) | 0.3671 | 0.1502 | 0.2287 | 0.6624 |
| **أحسن إعداد (الخطوة 10)**: BM25 + WordNet lemmatizer، title+author+text | 0.359 | 0.155 | **0.2344** | 0.6606 |

- Precision/Recall على **كل** المسترجَع: P = 0.035، R = 0.960 (استعلامات CISI طويلة فكل documents تقريباً بتتسترجع).
- **صفحاتك المتجمعة (124 صفحة، 12 query محكوم عليها)**: TF-IDF → MAP 0.656 · MRR 0.903 | BM25 → MAP 0.690 · MRR 0.854.
  الـ judgments اتعملت بقراءة الصفحات (pool = أول 30 من الموديلين + صفحات معروف إنها مناسبة)، وتتعدّل من صفحة Evaluation.
- **الـ assistant**: 201 صفحة محاضرات · AUC 0.996 · دقة 97.2% عند threshold 0.35.

## سيناريو للمناقشة (5 دقايق)

1. **Overview**: الـ 10 خطوات وكلها Done.
2. **Crawl the web**: `documents.json` فيه 124 صفحة، والـ crawler بيشتغل بنفس أسلوب Section 3.
3. **Preprocess & index ← Mini lab**: وصفات Section 5، الـ matrix والـ index والـ Boolean بنفس الإجابة.
4. **Search engine**: اكتب query ← افتح **Show the math** (نفس جدول Section 7: tf · df · idf · w · cosine).
5. **Evaluation** ← MAP/MRR وشكل كل query. **Optimization** ← 86 إعداد والأفضل.
6. **Ask the course**: "What is the Cranfield paradigm?" ← من المحاضرة 07 مع السلايد. بعدها "How does backpropagation work?" ← بيحوّل للنت.
