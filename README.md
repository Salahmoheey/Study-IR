# ⚡ Nova IR — Build Your Own Search Engine (CS418)

**Nova IR V2 · The Relevance Observatory**

New cinematic, responsive experience with **BM25 + pseudo-relevance feedback (PRF)** alongside BM25 and TF-IDF. On a deterministic 24-query CISI holdout (52 tuning queries), MAP improved from 0.2217 to 0.2360 (+6.5% relative), and MRR from 0.6198 to 0.6655; P@10 decreased slightly from 0.3500 to 0.3458. This is an internal holdout experiment, not an independent new benchmark. See [evaluation and reproducible experiments](ranking_v2/) and [V2 build source](web/build_v2.py).

> **[Explore the new Nova IR website →](https://salahmoheey.github.io/Study-IR/)** · [Full Streamlit lab](https://study-ir-x4sittjrmaw95yynejudxj.streamlit.app/) · [Jupyter notebooks](notebooks/)

### Interactive web experience

Search the 124 crawled pages or 1,460 CISI papers using TF-IDF and BM25. Inspect ranking scores and term statistics, explore the 10-stage pipeline, and compare the recorded benchmark results. The responsive, light/dark interface is hosted on GitHub Pages; the original Python and Streamlit app are preserved. See [web development and tests](web/) for the build workflow.

مشروع Information Retrieval كامل: **crawler → preprocessing → inverted index → TF-IDF + cosine → ranking → evaluation → optimization**،


## التشغيل

```bash
pip install -r requirements.txt
streamlit run app.py
```
Live demo: https://study-ir-x4sittjrmaw95yynejudxj.streamlit.app/

أول مرة بيحمّل بيانات NLTK لوحده (stopwords, punkt, wordnet). المحاضرات الـ 8 جوه `materials/` وجاهزة، والـ OCR بتاعها متخزّن.

اختبارات: `pytest -q` (28 test)

## صفحات الـ UI

| الصفحة | بتعمل إيه |
|---|---|
| 🏠 Overview | الـ 10 خطوات وحالة كل واحدة + بحث سريع |
| 💬 Ask the course | الـ chatbot: lectures أولاً، web fallback، مؤشر confidence، سلايد المحاضرة نفسه |
| 📚 Lecture library | رفع/حذف محاضرات (PDF, PPTX, DOCX, TXT, MD) + معايرة الـ threshold |
| 🕷️ 1 · Crawl the web | الـ crawler وتشغيله من الواجهة + عرض `documents.json` |
| 🧬 2-3 · Preprocess & index | مراحل الـ preprocessing، الـ inverted index، Boolean search، الـ matrix، Mini lab |
| 🔎 4-8 · Search engine | query vector، cosine، ranking، top X (rank · score · title · URL · snippet) + "Show the math" |
| 📊 9 · Evaluation | Precision · Recall · P@k · F1 · MAP · MRR على CISI وعلى صفحاتك |
| 🔧 10 · Optimization | مقارنة 86 إعداد واختيار الأفضل |

## الـ assistant (المحاضرات ثم النت)

1. السؤال بيتدوّر عليه في صفحات المحاضرات (201 صفحة/سلايد) بالـ TF-IDF + cosine.
2. بيطلع **confidence ∈ [0,1]** = `cosine(أحسن صفحة) × coverage` (coverage = نسبة كلمات السؤال المهمة الموجودة في المحاضرات أصلاً).
3. `confidence ≥ threshold` (الافتراضي **0.35**) ← الرد من المحاضرات مع اسم الملف ورقم الصفحة وزرار تحميل ومعاينة السلايد.
4. أقل من كده ← "الموضوع مش مشروح في المحاضرات" ← بحث على النت (DuckDuckGo بدون API key).
5. الـ chatbot (اختياري) بيكتب الشرح من الصفحات اللي اتسحبت: Claude / Gemini / أي OpenAI-compatible (Groq, OpenRouter…). حط الـ key في **⚙️ Assistant settings**. من غير key بيعرض الصفحات نفسها.
6. السؤال بالعربي: لو الـ chatbot شغال بيترجمه لإنجليزي للبحث ويرد بالعربي.

الـ threshold اتحدد **بالقياس**: `python calibrate_threshold.py` على 71 سؤال (41 من المحاضرات و30 من برّاها): AUC = 0.996، ودقة 97.2% عند 0.35، ومفيش سؤال من المحاضرات اتحوّل للنت.

## الملفات

```
app.py                  نقطة التشغيل (التنقل + التصميم)
views/                  صفحات Streamlit
ui_components.py        الـ theme والـ CSS والكومبوننتات
state.py                تحميل الـ collections والـ engines (cache)
preprocessing.py        الخطوة 2  (word_tokenize · lowercase · stop words · Porter/Snowball/Lancaster/lemma)
inverted_index.py       الخطوة 3  (pairs → sort → merge · postings · and/or/and-not · term-document matrix)
boolean_search.py       Boolean retrieval بالـ index وبالـ matrix (+ rarest-first)
ir_engine.py            الخطوات 4-8  (TF-IDF + cosine · BM25 bonus)
evaluator.py            الخطوة 9
optimizer.py            الخطوة 10
crawler.py              الخطوة 1
lecture_loader.py       قراءة المحاضرات + OCR cache
lecture_search.py       البحث في المحاضرات + confidence
assistant.py            الـ routing (lectures ↔ web)
chatbot.py, web_search.py
calibrate_threshold.py  معايرة الـ threshold
data/documents.json     124 صفحة من الـ crawler
data/cisi/              CISI + 76 query بـ relevance judgments + نتايج الـ optimization
data/web_judgments.json 12 query محكوم عليها على الصفحات المتجمعة
materials/              المحاضرات الـ 8
tests/                  28 test
```


## Team
1.Salah Mohy Mohamed

2.Ahmed Mohamed Eid

3.Romany Adel Khalil

4.Basmala Rady Mohamed

5.Hadeer gamal Fawzy

T.A: Nagwa Gamal

