"""
FastAPI backend for the ATS ML system.
Exposes a single /analyze endpoint that runs the trained ensemble model
(TF-IDF cosine similarity + Gradient Boosting classifier) on a
(resume_text, jd_text) pair and returns score + insights as JSON.

No LLM calls anywhere in this service.
"""
import os
import sys

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.inference import analyze_resume

app = FastAPI(
    title="ATS ML Scoring API",
    description="Pure ML (no LLM) resume-to-job-description ATS scoring engine.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=20, description="Raw resume text")
    jd_text: str = Field(..., min_length=20, description="Raw job description text")


class AnalyzeResponse(BaseModel):
    ats_score: float
    classifier_probability: float
    tfidf_similarity: float
    verdict: str
    domain_detected: str
    sub_scores: dict
    matched_skills: list
    missing_skills: list
    extra_skills: list
    resume_years_detected: int
    jd_years_required: int
    resume_degree_level: int
    jd_degree_level: int
    n_matched_skills: int
    n_required_skills: int
    suggestions: list


@app.get("/")
def root():
    return {"status": "ok", "service": "ATS ML Scoring API"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    try:
        result = analyze_resume(req.resume_text, req.jd_text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
