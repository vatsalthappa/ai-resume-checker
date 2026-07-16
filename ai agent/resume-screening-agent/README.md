# 🤖 AI Resume Screening Agent

An end-to-end AI agent that screens resumes against a job description using
**semantic similarity (Sentence Transformers)**, **rule-based skill/experience/
education/certification matching**, and **Groq LLM explanations** — all inside
a professional dark-themed **Streamlit** dashboard.

> Built for the Rooman Technologies **Junior AI Research Associate — 24-Hour
> AI Agent Challenge**.

**Repository description (GitHub):**
*AI-powered resume screening agent: semantic ranking with Sentence
Transformers, weighted multi-factor scoring, Groq LLM explanations, and a
Streamlit dashboard with CSV/JSON export.*

---

## ✨ Features

- 📄 Upload a **Job Description** (PDF / DOCX / TXT)
- 📚 Upload **20+ resumes** at once (PDF / DOCX / TXT)
- 🔍 Extracts **name, email, phone, skills, experience, education,
  certifications, projects** from every resume
- 🧹 Cleans and normalises extracted text (unicode, ligatures, whitespace)
- 🧠 Semantic similarity with **all-MiniLM-L6-v2** sentence embeddings
- 🧮 Weighted final score:

  ```
  Final Score = 50% Semantic Similarity
              + 20% Skill Match
              + 15% Experience Match
              + 10% Education Match
              +  5% Certification Match
  ```

- 🏆 Ranks candidates and highlights the **top candidate**
- 💬 **AI explanations via Groq** (llama-3.3-70b-versatile) with a
  deterministic rule-based fallback when no key is configured
- 📊 Dashboard: metrics, bar chart, pie chart, ranking table with progress
  bars, expandable candidate cards, **search / filters / sorting**
- ⬇️ Export results as **CSV** and **JSON** (download buttons + `output/`)

---

## 🚀 Quick Start

### 1. Clone & create a virtual environment

```bash
git clone https://github.com/<your-username>/resume-screening-agent.git
cd resume-screening-agent

# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install requirements

```bash
pip install -r requirements.txt
```

> The first analysis run downloads the `all-MiniLM-L6-v2` model (~90 MB).

### 3. Configure the API key

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

Edit `.env` and paste your key from <https://console.groq.com/keys>:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
```

Without a key the app still works — it falls back to rule-based explanations.

### 4. Run

```bash
streamlit run app.py
```

Open <http://localhost:8501>, upload `sample_data/job_description.txt` and the
resumes in `sample_data/`, then click **Analyze Candidates**.

### 5. Run the tests

```bash
pytest tests/ -v
```

---

## 📁 Folder Structure

```
resume-screening-agent/
├── app.py                  # Streamlit dashboard (entry point)
├── config.py               # Settings, .env loading, logging setup
├── requirements.txt
├── README.md
├── LICENSE
├── .env.example
├── .gitignore
├── utils/
│   ├── __init__.py
│   ├── constants.py        # Skill vocab, regexes, weights, headers
│   ├── models.py           # Dataclasses (profiles, scores, results)
│   ├── parser.py           # PDF/DOCX/TXT text extraction
│   ├── preprocessor.py     # Cleaning & normalisation
│   ├── extractor.py        # Entity extraction (name, skills, ...)
│   ├── scorer.py           # Embeddings + component scoring
│   ├── ranker.py           # Ranking, filtering, sorting
│   ├── exporter.py         # CSV / JSON export
│   ├── groq_client.py      # Groq LLM explanations + fallback
│   └── validator.py        # Upload & text validation
├── sample_data/            # 1 JD + 10 sample resumes
├── scripts/
│   └── generate_sample_pdfs.py  # Convert sample TXT files to PDF
├── tests/
│   └── test_agent.py       # 10 test cases with expected outputs
├── output/                 # Exported CSV / JSON results
└── assets/
    └── logo.svg            # Company logo placeholder
```

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[User uploads JD + resumes] --> B[validator.py<br/>type & size checks]
    B --> C[parser.py<br/>PyMuPDF / python-docx / txt]
    C --> D[preprocessor.py<br/>clean & normalise text]
    D --> E[extractor.py<br/>name, email, phone, skills,<br/>experience, education, certs, projects]
    D --> F[scorer.py<br/>all-MiniLM-L6-v2 embeddings<br/>cosine similarity]
    E --> G[scorer.py<br/>skill / experience / education /<br/>certification match]
    F --> H[Weighted Final Score<br/>50/20/15/10/5]
    G --> H
    H --> I[ranker.py<br/>rank + tie-break]
    I --> J[groq_client.py<br/>LLM explanation per candidate]
    J --> K[Streamlit dashboard<br/>metrics, charts, cards, filters]
    K --> L[exporter.py<br/>CSV / JSON download + output/]
```

---

## 🖼️ Screenshots

| View | Screenshot |
|---|---|
| Dashboard overview | `assets/screenshot_dashboard.png` *(placeholder)* |
| Candidate details | `assets/screenshot_candidate.png` *(placeholder)* |
| Charts & export | `assets/screenshot_charts.png` *(placeholder)* |

---

## ⚖️ Tradeoffs

- **Heuristic extraction over LLM extraction** — regex/vocabulary extraction
  is deterministic, free, fast and offline; an LLM would handle exotic resume
  layouts better but adds cost, latency and non-determinism to every file.
- **all-MiniLM-L6-v2** — small (~90 MB) and fast on CPU. Larger models
  (e.g. mpnet) score slightly better but multiply latency for a 20+ resume
  batch.
- **MiniLM's 256-token window** — embeddings capture the first part of each
  document, which usually contains the summary and skills. Chunk-and-pool
  embedding would cover long resumes fully at ~5x the compute.
- **Fixed skill vocabulary** — precise, explainable matching; genuinely novel
  skills outside the vocabulary are still captured indirectly by semantic
  similarity.
- **LLM only for explanations** — scores stay reproducible; the LLM adds
  recruiter-friendly narrative without influencing the ranking.
- **Session-state storage** — no database keeps setup at zero; results persist
  to `output/` but not across server restarts.

## 🔮 Future Improvements

- OCR (Tesseract) for scanned/image-only PDF resumes
- Chunked embeddings with mean/max pooling for long documents
- LLM-assisted extraction fallback for unusual resume layouts
- Configurable score weights from the UI
- Persistent storage (SQLite/Postgres) and screening history
- Bias/PII audit mode (mask names & photos before scoring)
- Batch email shortlist export and ATS (Greenhouse/Lever) integration
- Docker image + CI pipeline

---

## 📜 License

MIT — see [LICENSE](LICENSE).
