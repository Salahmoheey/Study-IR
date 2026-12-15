# ⚡ Nova IR — Build Your Own Search Engine (CS418)

مشروع Information Retrieval كامل: **crawler → preprocessing → inverted index → TF-IDF + cosine → ranking → evaluation → optimization**،
وفوقهم **course assistant** بيرد من المحاضرات الأول، ولو الموضوع مش موجود فيها بيدوّر على النت.

كل الكود مبني بنفس أسلوب وأكواد السكاشن (3 → 7) ومعادلات المحاضرات، ومتأكد منه بـ tests من الأمثلة المحلولة في السكاشن نفسها.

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

تفاصيل ربط كل خطوة بالسكشن والكود والأرقام: **PROJECT_STEPS.md**
