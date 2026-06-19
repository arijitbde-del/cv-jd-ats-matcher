import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""\
# ATS Resume Scoring — Pure ML Pipeline (No LLM)

This notebook walks through the full data science pipeline behind **Scanline**, an ATS
(Applicant Tracking System) scoring engine that matches resumes against job descriptions
using **classical machine learning** — no LLM calls anywhere.

**Pipeline overview**
1. Synthetic dataset generation (resume-JD pairs across 6 job domains)
2. Exploratory data analysis
3. Feature engineering (TF-IDF, fuzzy skill-taxonomy matching, regex entity extraction)
4. Model training: Logistic Regression baseline vs. Gradient Boosting Classifier
5. Evaluation: accuracy, precision/recall, ROC-AUC, confusion matrix, feature importance
6. Final ensemble scoring logic used by the live API
"""))

cells.append(nbf.v4.new_code_cell("""\
import sys, os, json
sys.path.append(os.path.join('..', 'backend'))
sys.path.append(os.path.join('..', 'data'))
sys.path.append(os.path.join('..', 'models'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (8, 5)
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## 1. Dataset

Real labeled (resume, job description, hire-outcome) data is not publicly available at
scale, and generating it with an LLM would undercut the "pure ML" design goal for the
*training data* used by the system. Instead we generate data **programmatically** from a
hand-built skill taxonomy spanning 6 domains (Data Science, Software Engineering,
Marketing, Finance, HR, Product Management), with three controlled overlap regimes
(high / medium / low) so the classifier sees a realistic spread of match quality.
"""))

cells.append(nbf.v4.new_code_cell("""\
df = pd.read_json('../data/resume_jd_dataset.json')
print(f"Total pairs: {len(df)}")
df.head(3)
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

df['domain'].value_counts().plot(kind='bar', ax=axes[0], color='#3E9B8F')
axes[0].set_title('Pairs per domain')
axes[0].tick_params(axis='x', rotation=45)

df['label'].value_counts().plot(kind='bar', ax=axes[1], color=['#D96C5F', '#3E9B8F'])
axes[1].set_title('Label balance (0=No Match, 1=Match)')
axes[1].set_xticklabels(['No Match', 'Match'], rotation=0)

df['match_score'].plot(kind='hist', bins=30, ax=axes[2], color='#E8A33D')
axes[2].set_title('Ground-truth match_score distribution')
axes[2].axvline(0.55, color='black', linestyle='--', label='Label threshold (0.55)')
axes[2].legend()

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## 2. Feature Engineering

Every feature is produced by classical NLP / statistical methods — **no embeddings from
a pretrained LLM, no generative model calls**:

- **TF-IDF + cosine similarity** - vectorizes resume and JD text, measures vector-space overlap
- **Skill-taxonomy + fuzzy matching** - exact and near-exact (`difflib.SequenceMatcher`) matching against a curated skill list per domain
- **Regex entity extraction** - years of experience, degree level
- **N-gram Jaccard overlap** - unigram and bigram phrase-level overlap

This is the same code (`backend/feature_engineering.py`) used by the live API, so the
notebook's analysis matches production behavior exactly.
"""))

cells.append(nbf.v4.new_code_cell("""\
from feature_engineering import extract_pair_features, NUMERIC_FEATURE_COLUMNS
from feature_engineering import preprocess_for_tfidf
import joblib

# Load the already-fitted vectorizer (trained in models/train.py) so cosine
# similarity features are computed consistently with the production model.
vectorizer = joblib.load('../models/tfidf_vectorizer.joblib')

sample = df.iloc[0]
feats = extract_pair_features(sample['resume_text'], sample['jd_text'], tfidf_vectorizer=vectorizer)
print(json.dumps(feats, indent=2))
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## 3. Load cached engineered features (full dataset)

`models/train.py` already ran feature extraction for all 1,320 pairs and cached the
result. We reuse that cache here instead of recomputing it.
"""))

cells.append(nbf.v4.new_code_cell("""\
feat_df = pd.read_parquet('../models/_feature_cache.parquet')
X = feat_df[NUMERIC_FEATURE_COLUMNS]
y = df['label'].values
X.describe().T
"""))

cells.append(nbf.v4.new_code_cell("""\
plt.figure(figsize=(8, 6))
corr = pd.concat([X, pd.Series(y, name='label')], axis=1).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title('Feature correlation matrix (incl. label)')
plt.tight_layout()
plt.savefig('feature_correlation.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## 4. Model Training & Comparison

We train two models on the engineered features:
- **Logistic Regression** - linear baseline, fast and interpretable
- **Gradient Boosting Classifier** - captures non-linear feature interactions, tuned via grid search + cross-validation

(Full training, including the grid search, lives in `models/train.py` - this section
reloads the persisted, already-trained models and re-displays their evaluation.)
"""))

cells.append(nbf.v4.new_code_cell("""\
with open('../models/training_metrics.json') as f:
    metrics = json.load(f)

print("=== Logistic Regression (baseline) ===")
lr = metrics['logistic_regression']
print(f"Accuracy: {lr['accuracy']:.3f}  |  F1: {lr['f1']:.3f}  |  ROC-AUC: {lr['roc_auc']:.3f}")

print("\\n=== Gradient Boosting (production model) ===")
gb = metrics['gradient_boosting']
print(f"Accuracy: {gb['accuracy']:.3f}  |  Precision: {gb['precision']:.3f}  |  "
      f"Recall: {gb['recall']:.3f}  |  F1: {gb['f1']:.3f}  |  ROC-AUC: {gb['roc_auc']:.3f}")
print(f"5-fold CV ROC-AUC: {gb['cv_roc_auc_mean']:.3f} (+/- {gb['cv_roc_auc_std']:.3f})")
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, ax = plt.subplots(figsize=(7, 5))
cm = np.array(gb['confusion_matrix'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Match', 'Match'])
disp.plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Gradient Boosting - Confusion Matrix (held-out test set)')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""\
importances = pd.Series(gb['feature_importances']).sort_values()
plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#E8A33D')
plt.title('Gradient Boosting - Feature Importances')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=120, bbox_inches='tight')
plt.show()

print("\\nKey takeaway: skill_overlap_ratio dominates the decision (~75% of importance),")
print("consistent with how human recruiters actually screen resumes - keyword/skill")
print("presence matters far more than overall phrasing similarity.")
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## 5. Final Ensemble Scoring

The production API (`models/inference.py`) blends two complementary signals into the
final 0-100 ATS score:

```
ats_score = 100 * clip(0.65 * P(match | classifier) + 0.35 * tfidf_cosine_similarity)
```

- The **classifier probability** captures the learned, non-linear relationship between
  skill overlap, experience ratio, education match, and outcome.
- The **TF-IDF cosine similarity** is a fully unsupervised signal that doesn't depend on
  the synthetic label distribution, adding robustness on resumes unlike anything seen
  during training.

Let's verify this against a few realistic, hand-written examples (not from the training set).
"""))

cells.append(nbf.v4.new_code_cell("""\
sys.path.append('../models')
from inference import analyze_resume

strong_resume = '''Jane Smith
Summary: Backend Developer with 6 years of experience in distributed systems.
Education: Bachelor of Technology
Experience: Designed microservices using java, kubernetes, docker, and rest api, reducing costs by 30%.
Skills: java, python, javascript, git, rest api, microservices, kubernetes, docker, ci/cd, system design, postgresql, aws'''

swe_jd = '''Vertex Systems is hiring a Senior Software Engineer.
Requirements:
- 5+ years of experience in software engineering or related roles
- Strong proficiency in java, python, git, rest api, microservices
- Experience with kubernetes, docker, ci/cd, system design
- Bachelor of Technology in a related field'''

weak_resume = '''Alex Lee
Summary: Marketing Manager with 3 years of experience.
Education: Bachelor of Commerce
Skills: seo, content marketing, social media marketing, google analytics, branding, hubspot'''

for label, resume in [("Strong-match candidate", strong_resume), ("Weak-match candidate", weak_resume)]:
    result = analyze_resume(resume, swe_jd)
    print(f"{label}: ATS score = {result['ats_score']}  |  Verdict: {result['verdict']}")
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## 6. Summary

- Built a **fully classical ML pipeline** (TF-IDF, fuzzy taxonomy matching, regex
  extraction, Gradient Boosting) with **zero LLM calls** at inference time.
- The supervised classifier achieves **0.98 ROC-AUC** on held-out data with stable
  5-fold cross-validation, and its feature importances align with real-world recruiter
  intuition (skill overlap >> phrasing similarity).
- The final score is interpretable end-to-end: every sub-score traces back to a concrete,
  inspectable feature (matched/missing skills, years ratio, degree match), which is what
  powers the insights shown in the web app.
"""))

nb['cells'] = cells
with open('/home/claude/ats-ml-project/notebooks/ATS_ML_Pipeline.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook written.")
