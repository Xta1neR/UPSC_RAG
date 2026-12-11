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

A full-fledged RAG-powered UPSC CSE preparation web app built to complete **NCERTs, Prelims & Mains PYQs, and Revision Notes in 75 days**, featuring:
- **Daily Flow:** Daily Summary → Chapters to Read & Editable Revision Notes → Topic-Related Prelims PYQs → 1 Daily Mains Writing Question
- **Weekly 6 DPPs:** Every 7th day (6 structured DPP sheets covering the week's 6 study days)
- **Quarterly Grand Exams:** Every 15 days (Days 15, 30, 45, 60, 75) with +2 / −0.67 scoring and Topic Mastery Matrix
- **Interactive RAG AI Tutor:** Grounded in 13,075+ NCERT & PYQ chunks with page citations (`Groq` primary + `Mistral` fallback)

## Local Setup
1. Copy `.env.example` to `.env` and add your `GROQ_API_KEY` and `MISTRAL_API_KEY`.
2. Run `python ingest.py` to index your PDFs into `data/corpus.sqlite` and `data/chroma`.
3. Start the web app: `python server.py` and open `http://localhost:8000`.

## Cloud Deployment (Hugging Face Spaces - Free Docker)
1. Push this folder to GitHub (`.env` and `data/` are gitignored).
2. Create a new **Docker Space** on Hugging Face Spaces and link/push this repo.
3. Add **Secrets** in Space Settings:
   - `UPSC_PIN` (required passphrase to lock your app)
   - `UPSC_ADMIN_TOKEN` (required to upload your corpus index)
   - `GROQ_API_KEY`
   - `MISTRAL_API_KEY`
4. Export & upload your local index once:
   ```bash
   python export_index.py
   python deploy_upload.py https://<your-user>-<your-space>.hf.space deploy_bundle.zip
   ```
