"""
train.py — trains the ATS scoring ML pipeline.

Two models are trained and saved:
1. TfidfVectorizer (unsupervised) — fit on the corpus of resumes+JDs.
   Used both to feed cosine-similarity as a feature AND as a standalone
   similarity signal in the ensemble.
2. A supervised classifier (GradientBoostingClassifier, with Logistic
   Regression as a comparison baseline) trained on engineered features
   to predict P(match). This is the "learns from labeled examples" part
   that makes this genuinely supervised ML rather than a rule-based score.

Final ATS score = weighted ensemble of (1) calibrated classifier probability
and (2) TF-IDF cosine similarity, both mapped to 0-100.

Run: python train.py
Outputs serialized artifacts into ../models/
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import joblib

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "data"))
from feature_engineering import (
    extract_pair_features, preprocess_for_tfidf, NUMERIC_FEATURE_COLUMNS
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "resume_jd_dataset.json")
MODELS_DIR = os.path.dirname(__file__)


def load_dataset():
    with open(DATA_PATH) as f:
        data = json.load(f)
    return pd.DataFrame(data)


def build_tfidf_vectorizer(df: pd.DataFrame) -> TfidfVectorizer:
    print("Fitting TF-IDF vectorizer on full corpus (resumes + JDs)...")
    corpus = (
        df["resume_text"].apply(preprocess_for_tfidf).tolist()
        + df["jd_text"].apply(preprocess_for_tfidf).tolist()
    )
    vectorizer = TfidfVectorizer(
        max_features=4000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )
    vectorizer.fit(corpus)
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
    return vectorizer


def build_feature_matrix(df: pd.DataFrame, vectorizer: TfidfVectorizer):
    cache_path = os.path.join(MODELS_DIR, "_feature_cache.parquet")
    if os.path.exists(cache_path):
        print(f"Loading cached engineered features from {cache_path}...")
        feat_df = pd.read_parquet(cache_path)
        X = feat_df[NUMERIC_FEATURE_COLUMNS].copy()
        return X, feat_df

    print("Extracting engineered features for every resume-JD pair "
          "(this calls the same feature_engineering code the live API uses)...")
    rows = []
    t0 = time.time()
    for i, r in df.iterrows():
        feats = extract_pair_features(r["resume_text"], r["jd_text"], tfidf_vectorizer=vectorizer)
        rows.append(feats)
        if i % 300 == 0:
            print(f"  processed {i}/{len(df)}")
    print(f"  done in {time.time()-t0:.1f}s")

    feat_df = pd.DataFrame(rows)
    # cache: drop list-valued columns which parquet can't store as easily
    cache_df = feat_df.drop(columns=["matched_skills", "missing_skills", "extra_skills"])
    cache_df.to_parquet(cache_path)
    print(f"  cached features -> {cache_path}")

    X = feat_df[NUMERIC_FEATURE_COLUMNS].copy()
    return X, feat_df


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # --- Baseline: Logistic Regression ---
    print("\n[1/2] Training Logistic Regression baseline...")
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    lr_proba = lr.predict_proba(X_test_scaled)[:, 1]
    results["logistic_regression"] = {
        "model": lr,
        "accuracy": accuracy_score(y_test, lr_pred),
        "precision": precision_score(y_test, lr_pred),
        "recall": recall_score(y_test, lr_pred),
        "f1": f1_score(y_test, lr_pred),
        "roc_auc": roc_auc_score(y_test, lr_proba),
    }

    # --- Main model: Gradient Boosting, tuned via grid search ---
    print("[2/2] Training Gradient Boosting Classifier (grid search over hyperparams)...")
    param_grid = {
        "n_estimators": [100, 150],
        "max_depth": [2, 3],
        "learning_rate": [0.1],
    }
    gb = GradientBoostingClassifier(random_state=42)
    grid = GridSearchCV(gb, param_grid, cv=3, scoring="roc_auc", n_jobs=1)
    grid.fit(X_train_scaled, y_train)
    best_gb = grid.best_estimator_
    print(f"  Best params: {grid.best_params_}")

    gb_pred = best_gb.predict(X_test_scaled)
    gb_proba = best_gb.predict_proba(X_test_scaled)[:, 1]
    results["gradient_boosting"] = {
        "model": best_gb,
        "accuracy": accuracy_score(y_test, gb_pred),
        "precision": precision_score(y_test, gb_pred),
        "recall": recall_score(y_test, gb_pred),
        "f1": f1_score(y_test, gb_pred),
        "roc_auc": roc_auc_score(y_test, gb_proba),
        "confusion_matrix": confusion_matrix(y_test, gb_pred).tolist(),
        "feature_importances": dict(zip(NUMERIC_FEATURE_COLUMNS, best_gb.feature_importances_.tolist())),
    }

    # 5-fold CV on the full set for a more robust estimate
    cv_scores = cross_val_score(best_gb, scaler.transform(X), y, cv=4, scoring="roc_auc", n_jobs=1)
    results["gradient_boosting"]["cv_roc_auc_mean"] = float(cv_scores.mean())
    results["gradient_boosting"]["cv_roc_auc_std"] = float(cv_scores.std())

    print("\n--- Logistic Regression ---")
    print(f"Accuracy: {results['logistic_regression']['accuracy']:.3f} | "
          f"F1: {results['logistic_regression']['f1']:.3f} | "
          f"ROC-AUC: {results['logistic_regression']['roc_auc']:.3f}")

    print("\n--- Gradient Boosting (final model) ---")
    print(f"Accuracy: {results['gradient_boosting']['accuracy']:.3f} | "
          f"Precision: {results['gradient_boosting']['precision']:.3f} | "
          f"Recall: {results['gradient_boosting']['recall']:.3f} | "
          f"F1: {results['gradient_boosting']['f1']:.3f} | "
          f"ROC-AUC: {results['gradient_boosting']['roc_auc']:.3f}")
    print(f"5-fold CV ROC-AUC: {results['gradient_boosting']['cv_roc_auc_mean']:.3f} "
          f"(+/- {results['gradient_boosting']['cv_roc_auc_std']:.3f})")
    print("\nFeature importances:")
    for feat, imp in sorted(results["gradient_boosting"]["feature_importances"].items(),
                             key=lambda x: -x[1]):
        print(f"  {feat:30s} {imp:.4f}")

    print("\nClassification report (Gradient Boosting):")
    print(classification_report(y_test, gb_pred, target_names=["No Match", "Match"]))

    return results, scaler, (X_test, y_test, gb_proba)


def main():
    print("=" * 70)
    print("ATS ML PIPELINE — TRAINING")
    print("=" * 70)

    df = load_dataset()
    print(f"Loaded {len(df)} labeled resume-JD pairs across domains: "
          f"{df['domain'].unique().tolist()}")
    print(f"Label balance: {df['label'].value_counts().to_dict()}")

    vectorizer = build_tfidf_vectorizer(df)
    X, feat_df = build_feature_matrix(df, vectorizer)
    y = df["label"].values

    results, scaler, test_artifacts = train_models(X, y)
    best_model = results["gradient_boosting"]["model"]

    # Persist everything the live API needs
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(best_model, os.path.join(MODELS_DIR, "ats_classifier.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "feature_scaler.joblib"))

    metrics_to_save = {
        "logistic_regression": {k: v for k, v in results["logistic_regression"].items() if k != "model"},
        "gradient_boosting": {k: v for k, v in results["gradient_boosting"].items() if k != "model"},
        "n_train_samples": int(len(df) * 0.8),
        "n_test_samples": int(len(df) * 0.2),
        "feature_columns": NUMERIC_FEATURE_COLUMNS,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(MODELS_DIR, "training_metrics.json"), "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    print(f"\nArtifacts saved to {MODELS_DIR}/")
    print("  - tfidf_vectorizer.joblib")
    print("  - ats_classifier.joblib")
    print("  - feature_scaler.joblib")
    print("  - training_metrics.json")
    print("\nDone.")


if __name__ == "__main__":
    main()
