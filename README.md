---
title: UPSC CSE 75-Day RAG Agent
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# UPSC CSE 75-Day Foundation RAG AI Agent

A full-stack, mobile-first **Retrieval-Augmented Generation (RAG)** study companion engineered to guide UPSC CSE (Prelims + Mains) and CAPF aspirants through **NCERTs, Prelims & Mains PYQs, Revision Notes, Weekly DPPs, and 15-Day Grand Exams in 75 days**.

---

## Key Features

- **75-Day Structured Curriculum (`planner.py`):** Weight-balanced daily NCERT reading schedule across 5 × 15-day Quarters (Days 1–75), plus automated multi-pass revision mode from Day 76+.
- **Daily Learning Packet (`daily.py`):**
  - **Daily Briefing:** Synthesized mission and high-yield themes for the day.
  - **Chapter Reader & Editable Revision Notes:** Read indexed NCERT chapters page-by-page and customize auto-generated markdown notes.
  - **Topic-Linked Prelims PYQs:** Interactive MCQ drill (+2 / −0.67 marking), mistake tagging, and AI/RAG option-elimination explanations.
  - **Daily Mains Writing:** GS-mapped PYQ with directive breakdown, answer skeleton, 12-minute timer, and strict examiner rubric grading.
- **Weekly 6-DPP Packs:** Every 7th day generates 6 structured Daily Practice Papers covering the past week's study days.
- **Quarterly Grand Exams:** Days 15, 30, 45, 60, and 75 feature full-length milestone exams with a **Topic Mastery & Weakness Matrix**.
- **Interactive RAG AI Tutor (`study_engine.py`):** Grounded in **16,500+ NCERT & PYQ chunks** using Hybrid Retrieval (**BM25 with UPSC acronym expansion + Dense `BAAI/bge-small-en-v1.5` + Reciprocal Rank Fusion**) and page-level `[source_file, p. X]` citation verification.
- **Multi-Provider LLM Support:** Works with **Gemini**, **Groq**, **Mistral**, **OpenAI**, **Anthropic**, or local **Ollama** (plus extractive RAG fallback when no LLM is configured).
- **Mobile-Ready PWA:** Installable on Android/iOS via *Add to Home Screen* over local Wi-Fi or cloud HTTPS.

---

## Architecture

```text
upsc_rag/
├── server.py               # FastAPI backend, auth, rate limits, 5 AM scheduler
├── static/                 # Mobile-first PWA (index.html, manifest, service worker)
├── study_engine.py         # 6-stage RAG engine, LLM wrapper, citation verification
├── retriever.py            # ChunkDB (SQLite), BM25 + acronym expansion, Chroma / NumPy dense search
├── planner.py              # 75-day quarter/DPP/exam scheduler & Day 76+ revision loop
├── daily.py                # Daily packet generator & ntfy.sh push notifications
├── ingest.py               # PDF extraction, cached parallel OCR, chapter & PYQ splitting
├── link_pyqs.py            # Index-time hybrid matching of PYQs to NCERT chapters
├── audit_index.py          # Corpus & index quality verification
├── chapter_overrides.json  # Explicit chapter-to-page maps for NCERT PDFs
├── state_manager.py        # SQLite persistence for progress, notes, attempts, exams
├── config.py               # Centralized environment & tunable configuration
└── tests/                  # Unit & API tests (unittest / pytest compatible)
```

---

## Prerequisites

- **Python 3.11+** (tested on Python 3.12)
- **Tesseract OCR** *(optional, only needed during initial indexing of scanned PDFs)*
  - Windows: install Tesseract and set `TESSERACT_CMD` in `.env` if not on `PATH`
  - Linux/macOS: `sudo apt install tesseract-ocr` / `brew install tesseract`
- An API key from at least one supported LLM provider (**Gemini**, **Groq**, **Mistral**, **OpenAI**, **Anthropic**) or a local **Ollama** instance.

---

## Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Xta1neR/UPSC_RAG.git
   cd UPSC_RAG
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your preferred primary/fallback LLM and optional security PIN:
   ```env
   UPSC_LLM_PROVIDER=gemini
   UPSC_FALLBACK_LLM_PROVIDER=groq
   GEMINI_API_KEY=your_gemini_api_key_here
   GROQ_API_KEY=your_groq_api_key_here

   # Optional: lock access with a passphrase (required for cloud deployments)
   UPSC_PIN=choose_a_strong_passphrase
   ```

---

## Indexing Your Study Materials

1. Point `UPSC_CORPUS_DIR` (in `.env`, or default `file_list.txt`) to your folder of NCERT and UPSC Prelims/Mains PYQ PDFs.
2. Run the indexer (OCR results are cached in `data/ocr_cache/`):
   ```bash
   python ingest.py
   ```
   *(Use `python ingest.py --reindex` if you update `chapter_overrides.json` or splitting rules.)*
3. Verify corpus integrity before studying:
   ```bash
   python audit_index.py
   ```
   A clean index reports `0 failure(s)` in `data/index_audit.md`.

---

## Running & Using the App

1. **Start the server:**
   ```bash
   python server.py
   ```
2. **Open in your browser:**
   - Desktop: `http://localhost:8000`
   - Phone (same Wi-Fi): `http://<your-PC-LAN-IP>:8000` (printed in the terminal on startup)
   - On mobile, tap **Share / Menu → Add to Home Screen** to install as a standalone PWA.

### Study Workflow
1. **Unlock & Start:** Enter your `UPSC_PIN` (if set) and tap **↗** to start Day 1 immediately or schedule for 5:00 AM tomorrow.
2. **Today Tab:** Follow the 4 daily pillars—read your **Daily Briefing**, open & mark **NCERT Chapters** read, review/edit **Revision Notes**, complete the **Prelims PYQ Drill**, and write **1 Mains Answer** for rubric grading.
3. **AI Tutor Tab:** Ask questions scoped to *Today's Chapters*, *All NCERTs*, *PYQs Only*, or *Everything* with page citations.
4. **Timetable Tab:** Navigate the 5 × 15-day Quarters via the interactive calendar grid to preview upcoming days or revisit past packets.
5. **Notes Tab:** Search across all 16,500+ chunks and browse or download your saved/edited `.md` revision notes.
6. **Progress & Settings Tabs:** Track your streak, accuracy, weak topics, Grand Exam scores, switch LLM providers, or shift/rebuild your schedule.

---

## Slim 24/7 Deployment (Low-RAM / Docker / Cloud)

After indexing on your laptop, runtime does **not** require PyTorch, ChromaDB, PyMuPDF, or Tesseract—only `requirements-cloud.txt` and ~105 MB of exported data (`data/corpus.sqlite`, `data/vectors.npz`, `data/state.sqlite`, `data/models/`).

### Option A: Slim Local / Home Server
```bash
pip install -r requirements-cloud.txt
export UPSC_VECTORS=numpy
export UPSC_EMBED_BACKEND=fastembed
export UPSC_RERANK=0
python server.py
```

### Option B: Cloud Docker (Hugging Face Spaces / Fly.io / Render)
1. Push the repository (`.env` and `data/` are gitignored).
2. Set required secrets in your host's environment:
   - `UPSC_CLOUD=1`
   - `UPSC_PIN` (required passphrase)
   - `UPSC_ADMIN_TOKEN` (required for index upload)
   - `GEMINI_API_KEY` / `GROQ_API_KEY`
3. Export and upload your local index bundle once:
   ```bash
   python export_index.py
   python deploy_upload.py https://<your-app-url> deploy_bundle.zip
   ```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
*(Also compatible with `pytest`.)*

---

## Security Notes

- Always set `UPSC_PIN` when exposing the app beyond localhost.
- Keep `.env` and `data/` out of version control (already listed in `.gitignore`).
- Unset `UPSC_ADMIN_TOKEN` after uploading your index bundle in cloud environments.
