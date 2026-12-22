<div align="center">

# 🩺 Nabda | نَبْضَة

### *Every heartbeat of hesitation costs a life.*

**An AI first-aid assistant that turns a 327-page reference book into a clear, grounded answer in seconds.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![RAG](https://img.shields.io/badge/RAG-Hybrid%20%2B%20Rerank-teal) ![Languages](https://img.shields.io/badge/Languages-AR%20%7C%20EN-green)

<img src="images/nabda-ui.png" alt="Nabda interface" width="100%" />

[Problem](#-the-problem) · [Solution](#-the-solution) · [How it works](#️-how-it-works) · [What we built](#-what-we-built) · [Quick start](#-quick-start) · [What we learned](#-what-we-learned) · [Limitations](#️-known-limitations)

</div>

---

## 🚨 The Problem

In the first moments of an emergency (a burn, choking, bleeding, fainting) people freeze. Not only from fear, but because they **don't know what to do**, and there is no time to search a large manual for the right page. A general chatbot is no better: it can give a confident answer with no source.

## 💡 The Solution

**Nabda** is a RAG (Retrieval-Augmented Generation) web app built on the **First Aid Reference Guide, 4th Edition** (St. John Ambulance Canada). Instead of letting the model invent an answer, the system searches the book, retrieves the passages closest to the question, and makes the model answer **from those passages only**, with the section and page number attached.

- Ask in Arabic or English, in everyday language
- Structured answers: *Immediate Actions / Avoid / When to Call Emergency Services / Additional Notes*
- Optionally show the sources behind each answer: section, page, score and confidence level

![Nabda at a glance](images/at-a-glance.png)

---

## ⚙️ How It Works

![Pipeline](images/pipeline.png)

**Offline stage (run once, `build_index.py`):** extract text with Docling and images with PyMuPDF, clean PDF artifacts (ligatures, broken words, front matter), split the text into chunks whose size is derived from the book's own statistics with 30% overlap, then build three indexes: TF-IDF, BM25 and embeddings.

**Online stage (`app.py` + `rag_core.py`):**

1. Correct spelling in the question and translate it to English, because the index is in English
2. Expand the query with medical synonyms
3. Hybrid search: BM25 (50%) + semantic search (50%), returning 40 chunks
4. A cross-encoder reranks them and keeps the best 10
5. Build the context: at most 8 chunks and 1,500 words, with duplicates removed
6. The LLM (Groq, or a local Ollama server) answers from that context only
7. Translate the answer to Arabic and show the sources

---

## 🧠 What We Built

| Component | Technology |
|---|---|
| Content extraction | Docling + PyMuPDF |
| Keyword search | TF-IDF + BM25 (a custom `MiniBM25` implementation) |
| Semantic search | `all-MiniLM-L6-v2` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L12-v2` |
| Generation | Groq (`openai/gpt-oss-20b` with fallbacks) or Ollama |
| Language handling | `langdetect` + `deep-translator` |
| UI | Streamlit with an Arabic RTL design and shortcut buttons for common cases (bleeding, burns, choking, CPR, fractures, stings) |

### Project Structure

```
├── app.py                 # Streamlit UI and answering pipeline
├── rag_core.py            # Search, reranking, context, prompt, LLM calls
├── build_index.py         # Builds the indexes from the PDF (run once)
├── data/                  # Prebuilt indexes (536 chunks)
├── pdf_images/            # Images extracted from the book
├── requirements.txt       # Runtime dependencies
└── requirements-build.txt # Index-building dependencies only
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The indexes are already in `data/`, so there is nothing to build to try it.

**LLM key:** add `GROQ_API_KEY` to Streamlit secrets or as an environment variable. If it is missing, the app tries Ollama at `http://localhost:11434`. You can change the model with `LLM_MODEL_NAME` without editing the code.

**To rebuild the index with your own copy of the book:**

```bash
pip install -r requirements-build.txt
python build_index.py --pdf "First aid reference guide_V4.1_Public.pdf"
```

---

## 🎓 What We Learned

- **One search method is not enough.** Keyword search catches exact medical terms and embeddings catch meaning, so we combined them.
- **Retrieval is not the final ranking.** A fast search gathers candidates and a cross-encoder orders them.
- **Chunking decides answer quality.** We derived chunk sizes from the book's statistics instead of fixed numbers.
- **Language is an engineering problem.** The index is English, so we translate the question before search and the answer after generation.
- **A strict prompt reduces invention.** The rules (context only, at most 5 points per section, no repetition) keep answers short and direct.
- **Separate building from serving.** Heavy libraries such as Docling are needed only to build the index, so the deployed app stays light.

## ⚠️ Known Limitations

- **The confidence threshold is off by default.** `MIN_CHUNK_SCORE = -1000` lets every chunk through, so refusal depends on the prompt instruction (the model replies "I couldn't find this information..." when the context is weak). For a real threshold, tune it after checking the score range in the logs.
- **Confidence labels (High / Medium / Low)** come from the rerank score with approximate thresholds.
- **Page images:** they are extracted and mapped to pages, but the current UI does not display them. It shows the sources table and the chunk text.
- **Machine translation:** the Arabic answer is machine-translated from English, so it should be medically reviewed before any serious use.
- **No quantitative evaluation yet** (Recall@k, answer accuracy, clinical review). `evaluate_answer` exists in the code but is not used by the UI.
- **Single source:** the system only covers what is in one book.
- The `SETUP.md` file mentioned in the code is not in the repository.

## 🗺️ Roadmap

- [ ] Set a real confidence threshold from measured data
- [ ] Show the source page image next to each answer
- [ ] Build an evaluation set and add clinical review of answers
- [ ] Improve Arabic translation of medical terms
- [ ] Add more first-aid references

---

## 🛑 Disclaimer

Nabda is an **educational and quick-reference tool**. It is not a substitute for medical advice or emergency services. In a real emergency, call your local emergency number immediately.

<div align="center"><i>Every heartbeat of hesitation costs a life.</i></div>
