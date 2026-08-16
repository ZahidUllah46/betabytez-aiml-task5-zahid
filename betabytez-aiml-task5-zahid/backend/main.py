"""
main.py
-------
FastAPI backend for the BetaBytez AI-Powered Resume Screener (Capstone Task 5).

Endpoints:
    GET  /health              -> simple health check
    POST /screen               -> upload a job description + multiple resumes,
                                   returns ranked candidates with scores,
                                   matched/missing skills, and AI summaries.

Run locally:
    uvicorn main:app --reload --port 8000

Deploy:
    Render / Railway (see README for step-by-step instructions).
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from scorer import extract_text, compute_fit_scores, _EMBEDDING_BACKEND

app = FastAPI(
    title="BetaBytez Resume Screener API",
    description="AI-powered resume ranking, skill extraction, and candidate summaries.",
    version="1.0.0",
)

# Allow the Streamlit / React frontend (running on a different host) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your frontend's URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_RESUMES = 20
ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")


@app.get("/health")
def health():
    return {"status": "ok", "embedding_backend": _EMBEDDING_BACKEND}


@app.post("/screen")
async def screen_resumes(
    job_description: str = Form(..., description="Full text of the job description"),
    resumes: List[UploadFile] = File(..., description="One or more resume files (pdf/docx/txt)"),
):
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description cannot be empty.")

    if len(resumes) == 0:
        raise HTTPException(status_code=400, detail="At least one resume file is required.")

    if len(resumes) > MAX_RESUMES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many resumes uploaded. Max is {MAX_RESUMES}, got {len(resumes)}.",
        )

    parsed_resumes = {}
    for uploaded in resumes:
        if not uploaded.filename.lower().endswith(ALLOWED_EXTENSIONS):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type for '{uploaded.filename}'. "
                       f"Allowed: {ALLOWED_EXTENSIONS}",
            )
        content = await uploaded.read()
        try:
            text = extract_text(content, uploaded.filename)
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"Could not parse '{uploaded.filename}': {str(e)}",
            )
        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail=f"'{uploaded.filename}' appears to be empty or unreadable "
                       f"(e.g. a scanned/image-only PDF).",
            )
        parsed_resumes[uploaded.filename] = text

    try:
        ranked = compute_fit_scores(job_description, parsed_resumes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")

    return {
        "job_description_preview": job_description[:200],
        "candidate_count": len(ranked),
        "embedding_backend": _EMBEDDING_BACKEND,
        "results": ranked,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
