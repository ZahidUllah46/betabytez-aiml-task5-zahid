"""
app.py
------
Streamlit frontend for the BetaBytez AI-Powered Resume Screener.

Run locally (with backend already running on :8000):
    streamlit run app.py

Set BACKEND_URL as an environment variable when deploying, e.g.:
    BACKEND_URL=https://your-backend.onrender.com
"""

import os
import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="BetaBytez Resume Screener", page_icon="🧠", layout="wide")

st.title("🧠 AI-Powered Resume Screener")
st.caption("Upload a job description and multiple resumes — get ranked candidates, "
           "matched skills, and AI-generated summaries in seconds.")

with st.sidebar:
    st.header("⚙️ Backend")
    st.write(f"API: `{BACKEND_URL}`")
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=5).json()
        st.success(f"Connected ✅ (engine: {health.get('embedding_backend')})")
    except Exception:
        st.error("Backend unreachable. Start the FastAPI server first.")

st.subheader("1. Paste the Job Description")
job_description = st.text_area(
    "Job description",
    height=180,
    placeholder="e.g. We are looking for a Python developer with experience in "
                "machine learning, FastAPI, and cloud deployment...",
)

st.subheader("2. Upload Resumes")
uploaded_files = st.file_uploader(
    "Upload one or more resumes (PDF, DOCX, or TXT)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

run = st.button("🔍 Screen Candidates", type="primary", use_container_width=True)

if run:
    if not job_description.strip():
        st.warning("Please paste a job description first.")
    elif not uploaded_files:
        st.warning("Please upload at least one resume.")
    else:
        with st.spinner("Scoring candidates..."):
            files = [
                ("resumes", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                for f in uploaded_files
            ]
            data = {"job_description": job_description}
            try:
                response = requests.post(f"{BACKEND_URL}/screen", data=data, files=files, timeout=120)
                response.raise_for_status()
                payload = response.json()
            except requests.exceptions.HTTPError as e:
                st.error(f"Backend error: {e.response.json().get('detail', str(e))}")
                st.stop()
            except Exception as e:
                st.error(f"Could not reach backend: {e}")
                st.stop()

        results = payload["results"]
        st.success(f"Screened {payload['candidate_count']} candidate(s) "
                    f"using the '{payload['embedding_backend']}' engine.")

        # --- Ranked table ---------------------------------------------------
        st.subheader("📊 Ranked Candidates")
        df = pd.DataFrame([
            {
                "Rank": i + 1,
                "Candidate File": r["filename"],
                "Fit Score (%)": r["score"],
                "Matched Skills": ", ".join(r["matched_skills"]) or "—",
                "Missing Skills": ", ".join(r["missing_skills"]) or "—",
            }
            for i, r in enumerate(results)
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)

        # --- Chart: score comparison (required visualization) --------------
        st.subheader("📈 Score Comparison")
        fig, ax = plt.subplots(figsize=(8, max(2, 0.5 * len(results))))
        names = [r["filename"] for r in results]
        scores = [r["score"] for r in results]
        colors = ["#2E7D32" if s >= 75 else "#F9A825" if s >= 50 else "#C62828" for s in scores]
        ax.barh(names, scores, color=colors)
        ax.set_xlabel("Fit Score (%)")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        for i, s in enumerate(scores):
            ax.text(s + 1, i, f"{s}%", va="center")
        st.pyplot(fig)

        # --- Per-candidate detail cards --------------------------------------
        st.subheader("🗂️ Candidate Summaries")
        for r in results:
            with st.expander(f"{r['filename']} — {r['score']}%"):
                st.write(r["summary"])
                st.markdown(f"**Matched skills:** {', '.join(r['matched_skills']) or 'None'}")
                st.markdown(f"**Missing skills (from JD):** {', '.join(r['missing_skills']) or 'None'}")

st.divider()
st.caption("BetaBytez Summer Internship 2026 — AI/ML Track — Capstone Project")
