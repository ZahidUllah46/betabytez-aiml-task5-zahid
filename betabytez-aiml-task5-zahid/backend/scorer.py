"""
scorer.py
----------
Core AI engine for the Resume Screener.

Responsibilities:
1. Extract raw text from resumes (PDF / DOCX / TXT).
2. Convert Job Description + Resume text into embeddings.
3. Compute a semantic "fit score" using cosine similarity.
4. Extract matched skills using a curated skills taxonomy.
5. Generate a short extractive AI summary for each candidate.

Design notes (documented for the README as required by the task):
- We use Sentence-Transformers (all-MiniLM-L6-v2) as the primary embedding
  model because it is small (~80MB), fast on CPU, and free to run locally —
  important for free-tier deployment (Render/Railway have limited RAM).
- If sentence-transformers is not available at runtime (e.g. install
  restrictions on the deploy target), we automatically fall back to a
  TF-IDF + cosine-similarity approach using scikit-learn so the app never
  fully breaks. This fallback is logged clearly in the API response.
"""

import re
import io
from typing import List, Dict, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Optional heavy imports (guarded so the app degrades gracefully)
# ---------------------------------------------------------------------------
_EMBEDDING_BACKEND = "sentence-transformers"
try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:  # pragma: no cover - fallback path
    _EMBEDDING_BACKEND = "tfidf"
    _model = None
    from sklearn.feature_extraction.text import TfidfVectorizer

# File parsing libs
from pypdf import PdfReader
import docx


# ---------------------------------------------------------------------------
# 1. Text extraction
# ---------------------------------------------------------------------------
def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract raw text from an uploaded resume file (pdf/docx/txt)."""
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text

    if filename_lower.endswith(".docx"):
        document = docx.Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in document.paragraphs)

    if filename_lower.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")

    raise ValueError(f"Unsupported file type: {filename}")


# ---------------------------------------------------------------------------
# 2. Skills taxonomy + extraction
# ---------------------------------------------------------------------------
SKILLS_TAXONOMY = [
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "sql", "r", "go", "rust",
    # AI / ML
    "machine learning", "deep learning", "nlp", "computer vision", "scikit-learn",
    "tensorflow", "pytorch", "keras", "pandas", "numpy", "opencv", "langchain",
    "llm", "generative ai", "data science", "statistics", "mlops",
    # Web / backend
    "fastapi", "flask", "django", "react", "node.js", "rest api", "graphql",
    "streamlit", "html", "css",
    # Data / infra
    "docker", "kubernetes", "aws", "azure", "gcp", "git", "ci/cd", "airflow",
    "spark", "hadoop", "mongodb", "postgresql", "mysql", "redis",
    # Soft / general
    "communication", "leadership", "project management", "agile", "scrum",
]


def extract_skills(text: str) -> List[str]:
    """Return the list of taxonomy skills found in the given text.

    Uses word-boundary matching so short skills like 'r' or 'go' don't
    false-positive inside unrelated words (e.g. 'experience', 'ago').
    Skills containing symbols (c++, c#) get a custom boundary since \\b
    doesn't work around non-word characters.
    """
    text_lower = text.lower()
    found = []
    for skill in SKILLS_TAXONOMY:
        escaped = re.escape(skill)
        if re.search(r"[a-z0-9+#]", skill[-1]) and skill[-1].isalnum():
            pattern = r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])"
        else:
            pattern = r"(?<![a-z0-9])" + escaped
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))


# ---------------------------------------------------------------------------
# 3. Embedding + similarity scoring
# ---------------------------------------------------------------------------
def _embed(texts: List[str]) -> np.ndarray:
    """Embed a list of texts using whichever backend is available."""
    if _EMBEDDING_BACKEND == "sentence-transformers":
        return _model.encode(texts, normalize_embeddings=True)

    # TF-IDF fallback: fit on all texts together so vector spaces match
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    # normalize rows so cosine similarity == dot product
    norms = np.linalg.norm(matrix.toarray(), axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix.toarray() / norms


def compute_fit_scores(job_description: str, resumes: Dict[str, str]) -> List[Dict]:
    """
    Compute a 0-100 fit score for each resume against the job description.

    Returns a list of dicts sorted by score descending:
    [{filename, score, matched_skills, missing_skills, summary}, ...]
    """
    names = list(resumes.keys())
    texts = [job_description] + [resumes[n] for n in names]
    embeddings = _embed(texts)

    jd_vec = embeddings[0]
    resume_vecs = embeddings[1:]

    jd_skills = set(extract_skills(job_description))

    results = []
    for name, vec, resume_text in zip(names, resume_vecs, [resumes[n] for n in names]):
        cosine_sim = float(np.dot(jd_vec, vec) / (
            np.linalg.norm(jd_vec) * np.linalg.norm(vec) + 1e-8
        ))
        score = round(max(0.0, min(1.0, (cosine_sim + 1) / 2)) * 100, 1)

        candidate_skills = set(extract_skills(resume_text))
        matched = sorted(jd_skills & candidate_skills)
        missing = sorted(jd_skills - candidate_skills)

        summary = generate_summary(resume_text, matched, score)

        results.append({
            "filename": name,
            "score": score,
            "matched_skills": matched,
            "missing_skills": missing,
            "summary": summary,
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# 4. Extractive summary generation (no external LLM API required)
# ---------------------------------------------------------------------------
def generate_summary(resume_text: str, matched_skills: List[str], score: float) -> str:
    """
    Build a short, human-readable summary without calling a paid LLM API.
    This keeps the platform fully free-tier deployable. (Swap this function
    for an OpenAI/Anthropic call if you want richer, generative summaries —
    see README "Extending with a real LLM" section.)
    """
    # crude "years of experience" extraction
    years_match = re.search(r"(\d+)\+?\s+years?", resume_text.lower())
    years_str = f"~{years_match.group(1)} years of experience" if years_match else "experience level not specified"

    skills_str = ", ".join(matched_skills[:6]) if matched_skills else "no direct skill overlap with the JD"

    if score >= 75:
        verdict = "Strong match"
    elif score >= 50:
        verdict = "Moderate match"
    else:
        verdict = "Weak match"

    return (
        f"{verdict} ({score}%). Candidate shows {years_str}. "
        f"Key overlapping skills: {skills_str}."
    )
