---
title: Tahqeeq Research Verifier
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---

# Tahqeeq · Bilingual Research & Claim Verifier (Urdu & English)

Full-stack academic research and claim verification application supporting **Urdu** and **English** text/voice input, multi-source paper retrieval (**OpenAlex**, **arXiv**, **Europe PMC**), **Google Gemini** (`google-genai`), and **Firebase Firestore** caching.

---

## Repository Structure

```text
research-verifier/
├── README.md
├── backend/
│   ├── .env.example
│   ├── requirements.txt
│   ├── seed_showcase.py
│   ├── tests/
│   │   ├── test_agents.py
│   │   ├── test_api.py
│   │   └── test_quote_verifier.py
│   └── app/
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── schemas/
│       │   └── models.py
│       ├── services/
│       │   ├── gemini_service.py
│       │   ├── paper_sources.py
│       │   └── firestore_service.py
│       ├── agents/
│       │   ├── search_agent.py
│       │   └── checker_agent.py
│       └── routes/
│           └── api.py
└── frontend/
    ├── .env.example
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css
        ├── types.ts
        ├── api/client.ts
        ├── utils/language.ts
        └── components/
            ├── Header.tsx
            ├── ShowcaseChips.tsx
            ├── QueryComposer.tsx
            ├── ConfirmationBox.tsx
            ├── ProgressBanner.tsx
            ├── SummaryBar.tsx
            └── PaperCard.tsx
```

---

## Firestore Schema

1. **`searches/{cache_key}`**
   - Deterministic `cache_key`: SHA-256 of `mode:depth:normalized_english_query`.
   - Stores `mode`, `depth`, `original_query`, `english_query`, `detected_language`, `summary`, `verdict_counts`, `verdict_summary_text`, `full_text_count`, `analyzed_count`, `full_text_coverage_text`, `papers[]`, `search_iterations[]`, optional `urdu_translation`, and `is_showcase` metadata.
2. **`papers/{paper_id}`**
   - Stores analyzed paper metadata, `text_source` (`"full_text"` | `"abstract_only"`), `stance`, `one_line_reason`, `main_claim`, `study_type`, `sample_size`, and `quotes[]` with verbatim verification statuses (`"verified"` | `"unverified"`).
3. **`showcase_queries/{cache_key}`**
   - Lightweight index for instant-loading showcase chips in the UI.

> **Local Dev Fallback:** If Firebase credentials are omitted and `ALLOW_LOCAL_CACHE_FALLBACK=true` in `backend/.env`, `FirestoreService` falls back to `backend/.local_firestore_cache.json` so you can test locally before wiring a GCP service account.

---

## Bounded Agent Loops

- **Search Agent (`backend/app/agents/search_agent.py`)** — max **3 iterations** (`retries < 3`):
  1. Queries OpenAlex + domain-appropriate secondary sources (Europe PMC / arXiv) and deduplicates by DOI and normalized title.
  2. Evaluates candidate sufficiency via Gemini.
  3. **Branch:** Exits when enough relevant candidates are found; otherwise refines/broadens the query via Gemini and loops until `retries == 3`.
- **Checker Agent (`backend/app/agents/checker_agent.py`)** — max **3 retries per paper**:
  1. Scores paper relevance (`Directly relevant`, `Partly relevant`, `Off-topic`) and drops `Off-topic`.
  2. Uses abstracts in **Quick** mode, or fetches free open-access XML/HTML/PDF in **Deep** mode.
  3. Extracts `main_claim`, `study_type` (if stated), `sample_size` (if stated), `stance`, and verbatim quotes.
  4. **Branch:** Verifies each quote directly against the retrieved text (exact + normalized fuzzy-whitespace match). If not found and `retries < 3`, re-prompts Gemini for an exact verbatim substring; after max retries, marks unverified quotes `"unverified"`.

---

## Setup & Running Locally

### 1. Backend Setup

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` and set:
- `GEMINI_API_KEY=<your Google Gemini API key>`
- `FIREBASE_CREDENTIALS_PATH=<path to service-account.json>` (or `FIREBASE_CREDENTIALS_JSON`)

Run the showcase seed script (pre-runs 4 curated topics including an Urdu claim and Pakistan wheat heat-stress research):

```bash
python seed_showcase.py
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Deploying to Hugging Face Spaces (Free Docker SDK)

This repository includes a root `Dockerfile` configured for **Hugging Face Spaces (Docker SDK)** on port `7860`:

1. Create a new Space on Hugging Face (`sdk: Docker`, CPU Basic free tier).
2. In Space **Settings → Variables and secrets**, add:
   - `GEMINI_API_KEY` (required secret)
   - `OPENALEX_API_KEY` (optional secret for higher OpenAlex rate limits)
   - Optional: `FIREBASE_CREDENTIALS_JSON` if you want persistent Firestore caching (otherwise it safely falls back to `/tmp/.local_firestore_cache.json` because `ALLOW_LOCAL_CACHE_FALLBACK=true` by default).
3. Push this repository to your Space remote (`git push space main`).

## Deploying to Google Cloud Run (Optional)

The same `Dockerfile` respects Cloud Run's injected `PORT` env var (defaulting to `7860` locally / on HF Spaces):

```bash
gcloud run deploy tahqeeq \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --cpu-throttling \
  --max-instances 1 \
  --timeout 360
```
