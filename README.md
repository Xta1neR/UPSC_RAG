<div align="center">

<img src="docs/banner.png" alt="UPSC CSE 75-Day RAG Agent Banner" width="100%" />

<br />

<img src="docs/logo.png" alt="UPSC_RAG Logo" width="96" />

# UPSC_RAG — 75-Day UPSC CSE Foundation RAG AI Agent

**Master all 275 Class 9–12 NCERT chapters, 4,106 Prelims PYQs, and 1,118 Mains PYQs in a structured 75-day sprint — powered by Hybrid RAG with page-level citations.**

[![CI](https://github.com/Xta1neR/UPSC_RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Xta1neR/UPSC_RAG/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2dd4bf.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![FastEmbed](https://img.shields.io/badge/Embeddings-FastEmbed_ONNX-6b82d6)](https://github.com/qdrant/fastembed)
[![PWA Ready](https://img.shields.io/badge/PWA-Mobile_&_Desktop-0d1117)](static/manifest.webmanifest)

[Features](#-key-features) · [Screenshots & Demo](#-screenshots--demo) · [Architecture](#-architecture--rag-pipeline) · [Quick Start](#-installation--local-setup) · [Deployment](#-deployment--docker) · [Roadmap](#-roadmap) · [FAQ](#-faq)

If this project helps your UPSC preparation, please consider giving it a **Star** or **Fork** to support open-source exam-tech!

</div>

---

## Table of Contents

- [Introduction & Problem Statement](#-introduction--problem-statement)
- [Target Audience](#-target-audience)
- [Key Features](#-key-features)
- [Screenshots & Demo](#-screenshots--demo)
- [Architecture & RAG Pipeline](#-architecture--rag-pipeline)
- [Technology Stack](#-technology-stack)
- [Supported AI Providers & Models](#-supported-ai-providers--models)
- [Dataset & Corpus Coverage](#-dataset--corpus-coverage)
- [Installation & Local Setup](#-installation--local-setup)
- [Usage & Example Queries](#-usage--example-queries)
- [Project Structure](#-project-structure)
- [Deployment & Docker](#-deployment--docker)
- [Troubleshooting](#-troubleshooting)
- [Known Limitations & Project Status](#-known-limitations--project-status)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [FAQ](#-faq)
- [License & Author](#-license--author)

---

## Introduction & Problem Statement

**UPSC_RAG** is an open-source, self-hosted, Retrieval-Augmented Generation (RAG) study platform built specifically for the **UPSC Civil Services Examination (CSE)** and **CAPF Assistant Commandant**.

### The Problem
UPSC aspirants face three chronic bottlenecks:
1. **Scattered Materials:** Class 9–12 NCERTs, Prelims PYQs, and Mains GS Papers 1–4 live in dozens of disconnected PDFs.
2. **LLM Hallucinations:** Generic AI chatbots invent article numbers, dates, and facts without textbook grounding.
3. **Inconsistent Revision:** Without a structured timetable, mistake log, and topic-linked PYQ drills, aspirants read chapters without testing retention.

### Motivation
**UPSC_RAG** unifies your NCERT PDFs and UPSC PYQs into a single **citation-verified RAG workspace** that schedules all 275 NCERT chapters over 75 days, links every PYQ to its exact NCERT chapter, tracks every mistake until resolved, and runs smoothly on your laptop or phone (PWA) — even in **RAG-only offline mode** without an LLM key.

---

## Target Audience

- **UPSC CSE Aspirants** (Prelims + Mains foundation from Class 9–12 NCERTs)
- **UPSC CAPF (AC) Aspirants** (Paper-I objective & Paper-II analytical writing)
- **AI / RAG Engineers** looking for a production-grade Hybrid Search (BM25 + Dense + RRF) reference app in Python & FastAPI

---

## Key Features

- **75-Day Structured Sprint Planner:** Automatically distributes all 275 NCERT chapters (Classes 9–12 across History, Geography, Art & Culture, Polity, Economy, Science & Tech, and Sociology) across 60 study days, 10 Weekly 6-DPP days, and 5 Quarterly Grand Exams (Days 15, 30, 45, 60, 75), followed by multi-pass Revision Mode (Day 76+).
- **Interactive RAG AI Tutor:** Ask doubts scoped to **Today's Chapters**, **All NCERTs**, **PYQs Only**, or **Everything**. Responses enforce `[source_file, p. X]` citations and automatically flag any unverified citations or `[Exam Synthesis — Outside Corpus]` points.
- **NCERT Library & On-Demand Notes:** Browse all 275 chapters by Subject & Class, read full chapter text, mark chapters read, and generate or edit personal Markdown revision notes anytime.
- **4,106+ Prelims PYQ Practice Bank & Mistake Review:** Filter all Prelims PYQs by Subject, Topic, Unseen/All, **Bookmarked**, or **Unresolved Mistakes**. Correct re-attempts automatically resolve prior mistakes in `mistake_log`.
- **Daily Mains Writing & Rubric Grading:** Includes directive breakdowns (`Critically Examine`, `Elucidate`, `Discuss`, etc.), 12-minute answer timer, RAG-grounded answer skeletons, and strict 10-mark UPSC rubric grading.
- **Weekly 6-DPP Packs & Quarterly Grand Exams:** Every 7th day generates 6 structured Daily Practice Papers; every 15th day runs a 30-MCQ + 4-Mains Grand Exam with `+2 / -0.67` CSE Prelims scoring and a **Topic Mastery Matrix**.
- **Privacy-First & Offline-Capable PWA:** All progress, notes, bookmarks, and analytics persist locally in SQLite (`data/state.sqlite`), with optional PIN protection (`UPSC_PIN`) and mobile-responsive PWA UI.

---

## Screenshots & Demo

<div align="center">

### Animated Walkthrough
<img src="docs/demo.gif" alt="UPSC_RAG Animated Demo Walkthrough" width="820" />

</div>

| RAG AI Tutor (Desktop) | Mobile PWA View |
| :---: | :---: |
| <img src="docs/screenshots/ai-tutor.png" alt="RAG AI Tutor answering with grounded NCERT citations" width="520" /> | <img src="docs/screenshots/mobile-view.png" alt="Mobile responsive PWA view of UPSC_RAG" width="240" /> |

> **Want to try it live?** Follow the [Local Setup](#-installation--local-setup) below — it launches in under 2 minutes on `http://localhost:8000` (and on your phone over Wi-Fi).

---

## Architecture & RAG Pipeline

```mermaid
flowchart LR
    A[NCERT & PYQ PDFs] -->|PyMuPDF + Tesseract OCR| B[Chunker & PYQ Parser]
    B --> C[(corpus.sqlite\nText + Metadata + PYQ Links)]
    B --> D[(Chroma / vectors.npz\nFastEmbed BGE-small-en-v1.5)]
    Q[Aspirant Query] --> E[Acronym Expansion + BM25]
    Q --> F[Dense Cosine Search]
    E --> G[Reciprocal Rank Fusion]
    F --> G
    G --> H[Citation-Verified LLM / RAG Fallback]
    H --> I[FastAPI + PWA UI]
    I <--> J[(state.sqlite\nProgress, Notes, Mistakes, Bookmarks)]
```

### How the RAG Pipeline Works
1. **Ingestion (`ingest.py`):** Extracts text via PyMuPDF (with parallel cached Tesseract OCR fallback for scanned pages), splits NCERTs into chapters using TOC/regex/overrides, and parses Prelims/Mains PYQs (`pyq_parse.py`) with 4-option and answer-key extraction.
2. **PYQ-to-NCERT Linking (`link_pyqs.py`):** Computes hybrid dense + BM25 similarity between every PYQ and NCERT chapter, storing top chapter matches in `pyq_links`.
3. **Hybrid Retrieval (`retriever.py`):** Expands UPSC acronyms (`DPSP`, `CAG`, `RBI`, `FR`, `MSP`, etc.) for `BM25Okapi` sparse search, fuses with `BAAI/bge-small-en-v1.5` dense cosine search via **Reciprocal Rank Fusion (RRF)**, and optionally reranks with a cross-encoder.
4. **Grounding & Verification (`study_engine.py`):** Prompts enforce `[source_file, p. X]` citations; `verify_citations()` checks every cited page against retrieved chunks and flags mismatches.

---

## Technology Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic |
| **Sparse Retrieval** | `rank-bm25` (`BM25Okapi`) with UPSC acronym expansion |
| **Dense Retrieval** | `fastembed` (`BAAI/bge-small-en-v1.5` ONNX), `chromadb` (local) / `numpy` (`vectors.npz` slim runtime) |
| **PDF & OCR** | `pymupdf` (`fitz`), `pytesseract` (optional) |
| **Persistence** | SQLite (WAL mode) for `corpus.sqlite` and `state.sqlite` |
| **Frontend** | Vanilla HTML5 / CSS3 / ES6 PWA with Service Worker (`sw.js`) |
| **Testing & CI** | `unittest`, FastAPI `TestClient` (`httpx`), GitHub Actions |

---

## Supported AI Providers & Models

Configure your preferred provider in `.env` or via the in-app **Settings** tab (each provider stores its own isolated API key):

| Provider | Default Model | Notes |
|---|---|---|
| **Groq** | `qwen/qwen3.8-27b` | Fast cloud inference |
| **Gemini** | `gemini-flash-lite-latest` | Google AI Studio |
| **Mistral** | `mistral-small-latest` | Automatic fallback option |
| **OpenAI** | `gpt-4o-mini` | Compatible chat completions |
| **Anthropic** | `claude-sonnet-4-6` | Requires `anthropic>=0.40` |
| **Ollama** | `qwen2.5:7b` | 100% local, offline LLM |

> **No LLM key?** The app works out of the box in **RAG-Only Mode** — full NCERT reading, 4,106+ PYQ drills, mistake tracking, Grand Exam scoring, and grounded passage search work without any API key.

---

## Dataset & Corpus Coverage

Tested against a complete Class 9–12 NCERT + UPSC PYQ corpus:

| Category | Volume | Coverage |
|---|---|---|
| **NCERT Textbooks (Cl. 9–12)** | 31 PDFs | **275 / 275 chapters (100%)** across 7 subjects |
| **Prelims PYQs** | 10 PDFs | **4,106 questions** (with chapter links & keys) |
| **Mains GS Papers (1–4)** | 4 PDFs | **1,118 questions** (incl. GS-4 case studies) |

---

## Installation & Local Setup

### Prerequisites
- Python **3.10+** (tested on **3.12**)
- Git
- *(Optional)* Tesseract OCR binary if ingesting scanned PDFs

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Xta1neR/UPSC_RAG.git
cd UPSC_RAG
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Full local setup (ingestion + web app):
pip install -r requirements.txt

# Or slim runtime only (if using a pre-built corpus.sqlite + vectors.npz):
pip install -r requirements-cloud.txt
```

### 2. Configure Environment (`.env.example`)
Copy `.env.example` to `.env` and add your API key(s):
```bash
cp .env.example .env
```
Key variables in `.env`:
```env
UPSC_LLM_PROVIDER=groq
UPSC_FALLBACK_LLM_PROVIDER=mistral
GROQ_API_KEY=your_groq_api_key_here
MISTRAL_API_KEY=your_mistral_api_key_here
# Optional: GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY
# Optional security lock:
UPSC_PIN=choose_a_strong_passphrase
```

### 3. Ingest PDFs & Launch
```bash
# 1. Index your NCERT & PYQ PDFs (set UPSC_CORPUS_DIR if PDFs are elsewhere)
python ingest.py

# 2. Verify index quality
python audit_index.py

# 3. Start the web app (or double-click run_server.bat on Windows)
python server.py
```
Open **`http://localhost:8000`** on your laptop, or open the LAN URL printed in the terminal on your phone (same Wi-Fi).

---

## Usage & Example Queries

### CLI & Web Workflows
- **Web App:** Open `http://localhost:8000` → Tap **Start Day 1** → Follow `Daily Briefing → Chapters & Notes → Topic PYQs → Mains Writing`, or explore **PYQ Bank**, **NCERT Library**, **AI Tutor**, and **Timetable**.
- **CLI (`cli.py`):**
  ```bash
  python cli.py status
  python cli.py plan --day 1
  python cli.py pyq --subject Polity --n 10
  ```

### Example AI Tutor Queries & Outputs
- **Query:** *"What are Fundamental Rights and which articles cover Right to Equality?"*
  - **Grounded Output:** Returns structured UPSC points cited with `[NCERT-Class-11-Political-Science-Part-1.pdf, p. 31]` and `[social science demo part 1 class 9.pdf, p. 112]`, plus clickable citation chips below the answer.
- **Query:** *"What are the common UPSC Prelims traps in Monetary Policy & Repo Rate?"*
  - **Grounded Output:** Highlights extreme-word traps and RBI mechanism distinctions from Economics NCERTs, tagging any broader exam framing as `[Exam Synthesis — Outside Corpus]`.

---

## Project Structure

```text
UPSC_RAG/
├── .github/workflows/ci.yml   # Automated unittest CI on push/PR
├── docs/                      # Banner, logo, social preview, demo GIF & screenshots
├── static/                    # Responsive PWA frontend (index.html, sw.js, manifest)
├── tests/                     # Unit & API/security integration tests
├── config.py                  # Paths, models, sprint rules, acronyms, env config
├── ingest.py                  # PDF extraction, OCR cache, chapter & PYQ splitting
├── pyq_parse.py               # MCQ option, answer-key & explanation parser
├── link_pyqs.py               # Hybrid PYQ -> NCERT chapter linker
├── retriever.py               # ChunkDB (SQLite) + BM25 + FastEmbed/Chroma/NumPy RRF
├── study_engine.py            # Notes, PYQ/Mains, DPP, Grading, Exam & RAG Chat engine
├── planner.py                 # 75-day curriculum distributor & Day 76+ revision planner
├── daily.py                   # Daily packet builder & ntfy.sh push notifications
├── state_manager.py           # Persistent SQLite study state (progress, mistakes, bookmarks)
├── server.py                  # FastAPI backend, auth, rate limiting & static PWA host
├── export_index.py            # Export deploy_bundle.zip (corpus.sqlite + vectors.npz)
├── deploy_upload.py           # Upload deploy_bundle.zip to remote /api/admin/upload
├── audit_index.py             # Corpus & link quality auditor
├── requirements.txt           # Full local ingestion + app dependencies
├── requirements-cloud.txt     # Slim runtime dependencies (no PyTorch/Chroma)
└── requirements-dev.txt       # Cloud runtime + httpx for running test suite
```

---

## Deployment & Docker

### Docker (Slim 24/7 Runtime)
The included [Dockerfile](Dockerfile) uses `requirements-cloud.txt` + `UPSC_VECTORS=numpy` + `UPSC_EMBED_BACKEND=fastembed` (pre-baking `BAAI/bge-small-en-v1.5` into the image):
```bash
docker build -t upsc-rag .
docker run -p 7860:7860 -v upsc_data:/data \
  -e UPSC_CLOUD=1 -e UPSC_PIN="your_strong_pin" \
  -e UPSC_ADMIN_TOKEN="your_admin_token" \
  -e GEMINI_API_KEY="your_key" upsc-rag
```
Then export and upload your local index once:
```bash
python export_index.py
python deploy_upload.py http://localhost:7860 deploy_bundle.zip
```
Configuration templates for **Fly.io** ([fly.toml](fly.toml), [DEPLOY.md](DEPLOY.md)) and **Render** ([render.yaml](render.yaml)) are also included.

---

## Troubleshooting

- **`404` or `402` from LLM Provider:** Open **Settings → Test Connection** to see the exact provider error. Verify your API key and use an active model ID (e.g., `gemini-flash-lite-latest` for Gemini or `qwen/qwen3.8-27b` for Groq).
- **Empty Corpus / "Corpus index not uploaded yet":** Run `python ingest.py` locally (or upload `deploy_bundle.zip` in cloud mode).
- **Tests fail with missing `httpx`:** Install dev dependencies via `pip install -r requirements-dev.txt`.
- **Port 8000 already in use:** Set `UPSC_PORT=8080` in `.env` or environment variables.

---

## Known Limitations & Project Status

- **Status:** Actively maintained and production-ready for personal/self-hosted study (`18/18` automated tests passing).
- **PDF Layouts:** Unusual third-party PYQ PDFs may require custom chapter overrides in `chapter_overrides.json` (see `chapter_overrides.example.json`).
- **Single-User State:** `state.sqlite` is designed for a single aspirant (or family server) rather than multi-tenant public SaaS accounts.

---

## Roadmap

- [x] Hybrid BM25 + Dense RRF retrieval with UPSC acronym expansion & citation verification
- [x] 75-day NCERT syllabus planner (275/275 chapters) + Weekly 6-DPPs + Quarterly Grand Exams
- [x] Subject/Topic PYQ Practice Bank, Mistake Review & Persistent Bookmarks
- [x] On-demand NCERT Library & Editable Revision Notes
- [x] Automated GitHub Actions CI (`18/18` tests passing)
- [ ] Spaced-repetition (SM-2) flashcards from resolved/bookmarked PYQs
- [ ] Exportable PDF progress & Mastery Matrix report

---

## Contributing

Contributions, bug reports, and feature ideas are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a Pull Request.

```bash
python -m unittest discover -s tests -v
```

---

## FAQ

**Q: Do I need to keep my laptop on 24/7 if I run it locally?**  
**A:** No. You only need it running while actively studying. All progress, notes, bookmarks, and mistake logs are saved immediately to `data/state.sqlite`.

**Q: Does it work without a paid LLM API key?**  
**A:** Yes! In **RAG-Only Mode**, you can read all NCERT chapters, solve all 4,106+ Prelims PYQs, track mistakes, take Grand Exams, and search grounded corpus passages without any API key.

**Q: Can I use it on my phone?**  
**A:** Yes. Open the LAN URL printed by `python server.py` on your phone (same Wi-Fi) and tap **Add to Home Screen** to use it as a mobile PWA.

---

## License & Author

- **License:** Distributed under the [MIT License](LICENSE).
- **Author:** [@Xta1neR](https://github.com/Xta1neR)
- **Repository:** [https://github.com/Xta1neR/UPSC_RAG](https://github.com/Xta1neR/UPSC_RAG)

> **Acknowledgements:** Built for the UPSC CSE community with FastAPI, FastEmbed, Rank-BM25, and PyMuPDF.

<div align="center">

**Found UPSC_RAG useful? Star the repo and share it with fellow aspirants!**

</div>
