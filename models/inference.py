"""
inference.py — loads the trained ML artifacts and serves predictions.

Final ATS score is an ensemble of:
  (a) supervised classifier's calibrated P(match)   [weight 0.65]
  (b) TF-IDF cosine similarity                      [weight 0.35]
both mapped to a 0-100 scale. The supervised model captures non-linear
interactions the classifier learned from labeled data (e.g. that skill
overlap matters ~6x more than n-gram phrase overlap -- see feature
importances from training); the cosine similarity adds a complementary,
fully unsupervised signal that doesn't depend on the label distribution
used at training time, which improves robustness on resumes unlike
anything seen during training.
"""
import os
import sys
import numpy as np
import joblib

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "data"))

from backend.feature_engineering import extract_pair_features, preprocess_for_tfidf, NUMERIC_FEATURE_COLUMNS
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

MODELS_DIR = os.path.dirname(__file__)

ENSEMBLE_WEIGHTS = {"classifier": 0.65, "tfidf": 0.35}


class ATSEnginer:
    _instance = None

    def __init__(self):
        self.vectorizer = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
        self.classifier = joblib.load(os.path.join(MODELS_DIR, "ats_classifier.joblib"))
        self.scaler = joblib.load(os.path.join(MODELS_DIR, "feature_scaler.joblib"))

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def analyze(self, resume_text: str, jd_text: str) -> dict:
        feats = extract_pair_features(resume_text, jd_text, tfidf_vectorizer=self.vectorizer)

        X = pd.DataFrame([[feats[c] for c in NUMERIC_FEATURE_COLUMNS]], columns=NUMERIC_FEATURE_COLUMNS)
        X_scaled = self.scaler.transform(X)
        match_proba = float(self.classifier.predict_proba(X_scaled)[0, 1])

        tfidf_sim = feats["tfidf_cosine_similarity"]

        ensemble_score = (
            ENSEMBLE_WEIGHTS["classifier"] * match_proba
            + ENSEMBLE_WEIGHTS["tfidf"] * tfidf_sim
        )
        ats_score = round(float(np.clip(ensemble_score, 0, 1)) * 100, 1)

        # Sub-scores for the radar chart -- each on a 0-100 scale,
        # derived from the same engineered features (transparent, not a
        # black box on top of the black box).
        sub_scores = {
            "skill_match": round(feats["skill_overlap_ratio"] * 100, 1),
            "experience_match": round(min(1.0, feats["years_ratio"]) * 100, 1),
            "education_match": round(feats["degree_met"] * 100, 1),
            "content_similarity": round(tfidf_sim * 100, 1),
            "keyword_overlap": round(feats["unigram_overlap"] * 100, 1),
        }

        verdict = self._verdict(ats_score)

        return {
            "ats_score": ats_score,
            "classifier_probability": round(match_proba * 100, 1),
            "tfidf_similarity": round(tfidf_sim * 100, 1),
            "verdict": verdict,
            "domain_detected": feats["domain"],
            "sub_scores": sub_scores,
            "matched_skills": feats["matched_skills"],
            "missing_skills": feats["missing_skills"],
            "extra_skills": feats["extra_skills"],
            "resume_years_detected": feats["resume_years"],
            "jd_years_required": feats["jd_years"],
            "resume_degree_level": feats["resume_degree_level"],
            "jd_degree_level": feats["jd_degree_level"],
            "n_matched_skills": feats["n_matched_skills"],
            "n_required_skills": feats["n_required_skills"],
            "suggestions": self._suggestions(feats, ats_score),
        }

    @staticmethod
    def _verdict(score: float) -> str:
        if score >= 80:
            return "Excellent Match"
        if score >= 65:
            return "Strong Match"
        if score >= 50:
            return "Moderate Match"
        if score >= 30:
            return "Weak Match"
        return "Poor Match"

    @staticmethod
    def _suggestions(feats: dict, score: float) -> list:
        sugg = []
        if feats["missing_skills"]:
            top_missing = feats["missing_skills"][:5]
            sugg.append(
                f"Add these missing keywords if you have the experience: "
                f"{', '.join(top_missing)}."
            )
        if feats["years_ratio"] < 1.0 and feats["jd_years"] > 0:
            gap = feats["jd_years"] - feats["resume_years"]
            sugg.append(
                f"The role asks for {feats['jd_years']}+ years; your resume shows "
                f"{feats['resume_years']}. Consider highlighting relevant project "
                f"experience to close this {gap}-year gap."
            )
        if feats["degree_met"] < 1.0:
            sugg.append(
                "The job description implies a higher education level than what "
                "was detected on your resume. If you meet it, state your degree "
                "more explicitly near the top."
            )
        if feats["bigram_overlap"] < 0.05:
            sugg.append(
                "Your resume's phrasing differs a lot from the job description. "
                "Mirror key phrases (e.g. exact tool/skill names) to improve ATS "
                "keyword parsing."
            )
        if not sugg:
            sugg.append("Strong alignment overall — minor tailoring of phrasing "
                         "could push this even higher.")
        return sugg


def analyze_resume(resume_text: str, jd_text: str) -> dict:
    return ATSEnginer.get().analyze(resume_text, jd_text)


if __name__ == "__main__":
    resume = """John Doe
Summary: Data Scientist with 4 years of experience. Skilled in python, machine learning, pandas, sql.
Education: Master of Science
Experience: Built ML models using tensorflow and scikit-learn, resulting in 20% improvement in efficiency.
Skills: python, machine learning, pandas, sql, tensorflow, scikit-learn, tableau
"""
    jd = """Nimbus Tech is hiring a Data Scientist.
Requirements:
- 3+ years of experience in data science or related roles
- Strong proficiency in python, machine learning, statistics, sql, pandas
- Experience with deep learning, nlp, mlops
- Master of Science in a related field
"""
    import json
    result = analyze_resume(resume, jd)
    print(json.dumps(result, indent=2))
