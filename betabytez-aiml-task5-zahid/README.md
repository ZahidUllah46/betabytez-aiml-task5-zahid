# 🧠 BetaBytez AI Capstone — AI-Powered Resume Screener

**Track:** AI / ML | **Task:** Capstone (Task 5, Week 6) | **Program:** BetaBytez Summer Internship 2026

Upload a job description and multiple resumes → get candidates automatically
ranked by fit, matched/missing skills extracted, and a short AI-generated
summary per candidate — all through a clean web UI.

**Live URL:** `<< add your deployed frontend URL here after deployment >>`
**Backend API URL:** `<< add your deployed backend URL here after deployment >>`
**Demo video:** `<< add your Loom / screen-recording link here >>`

---

## 1. Platform Overview

| Piece | What it does |
|---|---|
| **AI core engine** | Embeds the job description and each resume into vectors and ranks candidates by cosine similarity (semantic "fit score"), plus a rule-based skills-taxonomy matcher for explainability. |
| **Backend** | FastAPI service exposing a single `/screen` endpoint that does parsing → embedding → scoring → summary generation. |
| **Frontend** | Streamlit app: upload JD + resumes, see a ranked table, a bar chart of scores, and per-candidate summary cards. |
| **Deployment** | Backend on Render/Railway, frontend on Streamlit Community Cloud (or Render as a second service). |

### Why this counts as the "core AI engine" (Task requirement #23)
The scoring pipeline uses **sentence embeddings + cosine similarity**
(`sentence-transformers/all-MiniLM-L6-v2`) to semantically compare the job
description against each resume — this is not simple keyword matching, it
understands meaning (e.g. "ML engineer" vs "machine learning developer").
If the embedding model can't be installed in a constrained deploy
environment, the app **automatically falls back to TF-IDF + cosine
similarity** (scikit-learn) so the platform never breaks — this fallback is
reported live in every API response via `embedding_backend`.

---

## 2. System Architecture Diagram

```
┌──────────────────────────┐
│        USER BROWSER       │
└─────────────┬─────────────┘
              │  (1) Uploads JD + resumes (pdf/docx/txt)
              ▼
┌──────────────────────────────────────┐
│     FRONTEND — Streamlit (app.py)      │
│  • File upload widgets                 │
│  • Calls backend via REST (requests)   │
│  • Renders ranked table + bar chart    │
│  • Shows per-candidate summary cards   │
└─────────────┬──────────────────────────┘
              │  (2) POST /screen  (multipart/form-data)
              ▼
┌────────────────────────────────────────────────┐
│      BACKEND — FastAPI (main.py)                 │
│  ┌────────────────────────────────────────────┐  │
│  │ scorer.py  — CORE AI ENGINE                  │  │
│  │  1. extract_text()   → pypdf / python-docx    │  │
│  │  2. extract_skills() → skills taxonomy regex  │  │
│  │  3. _embed()          → SentenceTransformer   │  │
│  │       (fallback: scikit-learn TF-IDF)         │  │
│  │  4. compute_fit_scores() → cosine similarity  │  │
│  │  5. generate_summary()   → extractive summary │  │
│  └────────────────────────────────────────────┘  │
└─────────────┬────────────────────────────────────┘
              │  (3) JSON: ranked candidates,
              │      scores, matched/missing skills,
              │      summaries
              ▼
┌──────────────────────────┐
│        USER BROWSER       │
│  sees ranked dashboard    │
└──────────────────────────┘

   Deployment:
   Frontend → Streamlit Community Cloud (or Render Web Service)
   Backend  → Render / Railway Web Service
```

---

## 3. Features

- ✅ Upload **multiple resumes** at once (PDF / DOCX / TXT)
- ✅ Semantic **fit-score ranking** (0–100%) per candidate
- ✅ **Skill extraction** — matched vs. missing skills against the JD
- ✅ **AI-generated summary** per candidate (extractive, no paid API needed)
- ✅ **Bar chart visualization** of candidate scores (required data viz)
- ✅ **Input validation** — bad file types / empty inputs return clean errors, no crashes
- ✅ Graceful **fallback embedding model** if the primary one can't load

---

## 4. Project Structure

```
betabytez-aiml-task5-yourname/
├── backend/
│   ├── main.py            # FastAPI app, /health and /screen endpoints
│   ├── scorer.py           # Core AI engine (parsing, embeddings, scoring, summaries)
│   └── requirements.txt
├── frontend/
│   ├── app.py               # Streamlit UI
│   └── requirements.txt
├── sample_data/
│   ├── sample_job_description.txt
│   ├── sample_resume_1.txt
│   └── sample_resume_2.txt
├── docs/
├── README.md
└── .gitignore
```

---

## 5. Run Locally

### Backend
```bash
cd backend
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Backend will be live at `http://localhost:8000` — check `http://localhost:8000/docs`
for interactive Swagger API docs.

### Frontend
In a **second terminal**:
```bash
cd frontend
pip install -r requirements.txt
export BACKEND_URL=http://localhost:8000   # Windows: set BACKEND_URL=http://localhost:8000
streamlit run app.py
```
Open the URL Streamlit prints (usually `http://localhost:8501`).

### Try it fast
Use the files in `sample_data/` — paste `sample_job_description.txt` into the
JD box and upload both `sample_resume_1.txt` and `sample_resume_2.txt`.

---

## 6. API Documentation

### `GET /health`
Returns service status and which embedding backend is active.
```json
{ "status": "ok", "embedding_backend": "sentence-transformers" }
```

### `POST /screen`
**Content-Type:** `multipart/form-data`

| Field | Type | Required | Notes |
|---|---|---|---|
| `job_description` | text (form field) | ✅ | Full JD text |
| `resumes` | file(s) | ✅ | One or more `.pdf` / `.docx` / `.txt`, max 20 |

**Example (curl):**
```bash
curl -X POST http://localhost:8000/screen \
  -F "job_description=Looking for a Python + ML engineer with FastAPI experience" \
  -F "resumes=@resume1.pdf" \
  -F "resumes=@resume2.docx"
```

**Example response:**
```json
{
  "job_description_preview": "Looking for a Python + ML engineer...",
  "candidate_count": 2,
  "embedding_backend": "sentence-transformers",
  "results": [
    {
      "filename": "resume1.pdf",
      "score": 82.4,
      "matched_skills": ["python", "machine learning", "fastapi"],
      "missing_skills": ["aws"],
      "summary": "Strong match (82.4%). Candidate shows ~5 years of experience. Key overlapping skills: python, machine learning, fastapi."
    }
  ]
}
```

**Error handling:** invalid file types, empty inputs, unreadable/scanned PDFs,
and >20 resumes all return a `4xx` status with a clear `detail` message
instead of crashing the server.

---

## 7. Deployment Guide (Free Tier)

### Backend → Render
1. Push this repo to GitHub.
2. On [render.com](https://render.com) → New → Web Service → connect the repo.
3. Root directory: `backend`
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Deploy — copy the resulting URL (e.g. `https://betabytez-resume-api.onrender.com`).

### Frontend → Streamlit Community Cloud
1. On [share.streamlit.io](https://share.streamlit.io) → New app → connect the repo.
2. Main file path: `frontend/app.py`
3. Under **Advanced settings → Secrets/Environment**, add:
   ```
   BACKEND_URL = "https://betabytez-resume-api.onrender.com"
   ```
4. Deploy — copy the resulting live URL and paste it at the top of this README.

> Note: Render's free tier spins down after inactivity — the first request
> after idle time can take ~30–50 seconds while it wakes up. This is
> expected behavior on free-tier hosting, not a bug.

---

## 8. Extending with a real LLM (optional)

The candidate summaries are currently generated **without** a paid LLM API
(extractive, template-based) so the whole platform can be deployed for free
with zero API keys. To swap in a generative LLM (OpenAI, Anthropic, etc.):

1. Replace `generate_summary()` in `backend/scorer.py` with an API call that
   sends the resume text + matched skills to your LLM of choice.
2. Store the API key as an environment variable (`OPENAI_API_KEY` etc.) —
   never commit it to GitHub.
3. Add the relevant SDK to `backend/requirements.txt`.

---

## 9. Tech Stack

`Python` · `Sentence-Transformers` · `scikit-learn (TF-IDF fallback)` ·
`FastAPI` · `Streamlit` · `pypdf` · `python-docx` · `Matplotlib` · `Pandas`

---

## 10. Author

BetaBytez Summer Internship 2026 — AI/ML Track — Capstone Project
