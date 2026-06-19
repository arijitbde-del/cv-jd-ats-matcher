"""
Feature engineering for resume <-> job description matching.

All features are derived via classical NLP / statistical methods:
- TF-IDF vectorization + cosine similarity (unsupervised similarity signal)
- Regex-based entity extraction (years of experience, education level)
- Skill-taxonomy matching with fuzzy string matching (handles variants like
  "scikit learn" vs "scikit-learn" vs "sklearn")
- N-gram overlap statistics

No LLM calls anywhere in this module.
"""
import re
import string
import sys
import os
from difflib import SequenceMatcher

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "data"))
from skill_taxonomy import SKILL_TAXONOMY, DEGREE_LEVEL, ALL_SKILLS_FLAT

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

DEGREE_PATTERNS = {
    3: [r"\bph\.?d\b", r"\bdoctor of philosophy\b", r"\bdoctorate\b"],
    2: [r"\bmaster\b", r"\bm\.?sc\b", r"\bm\.?tech\b", r"\bm\.?b\.?a\b", r"\bmasters?\b"],
    1: [r"\bbachelor\b", r"\bb\.?sc\b", r"\bb\.?tech\b", r"\bb\.?e\b", r"\bb\.?com\b", r"\bbachelors?\b"],
}

YEARS_PATTERNS = [
    r"(\d+)\+?\s*(?:years|yrs)\s*(?:of)?\s*experience",
    r"experience\s*(?:of)?\s*(\d+)\+?\s*(?:years|yrs)",
    r"(\d+)\+?\s*(?:years|yrs)\b",
]


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"[^a-z0-9\s\-\.\+]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_and_lemmatize(text: str):
    text = clean_text(text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return tokens


def preprocess_for_tfidf(text: str) -> str:
    return " ".join(tokenize_and_lemmatize(text))


def extract_years_of_experience(text: str) -> int:
    text_l = text.lower()
    candidates = []
    for pat in YEARS_PATTERNS:
        for m in re.finditer(pat, text_l):
            try:
                candidates.append(int(m.group(1)))
            except (ValueError, IndexError):
                continue
    if candidates:
        return max(candidates)
    return 0


def extract_max_degree_level(text: str) -> int:
    text_l = text.lower()
    best = 0
    for level, patterns in DEGREE_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_l):
                best = max(best, level)
    return best


def _normalize_skill(s: str) -> str:
    return re.sub(r"[\-\._]", " ", s.lower()).strip()


def _build_word_index(words):
    """Maps each distinct word -> sorted list of positions, so we only probe
    fuzzy-match windows near a plausibly-related word instead of sliding
    across the entire document for every skill (this is the change that
    takes this from O(skills * doc_length) to near O(skills))."""
    index = {}
    for i, w in enumerate(words):
        index.setdefault(w, []).append(i)
    return index


def fuzzy_skill_match(skill: str, text_norm: str, threshold: float = 0.86,
                       word_index=None, words=None) -> bool:
    """Word-boundary-aware match first (fast path) -- using regex \\b so
    short skill names like 'sql' don't false-positive inside unrelated
    words like 'postgresql'. Fuzzy fallback only probes windows that start
    with a word sharing a 3-char prefix with the skill's first word, which
    keeps near-miss spelling/format variants (e.g. 'scikit learn' vs
    'scikit-learn') without scanning the whole document."""
    skill_n = _normalize_skill(skill)
    if re.search(r"(?<![a-z0-9])" + re.escape(skill_n) + r"(?![a-z0-9])", text_norm):
        return True

    if words is None:
        words = text_norm.split()
    skill_words = skill_n.split()
    window = len(skill_words)
    if window == 0 or len(words) < window:
        return False

    if word_index is None:
        word_index = _build_word_index(words)

    first_prefix = skill_words[0][:3]
    candidate_starts = set()
    for w, positions in word_index.items():
        if w[:3] == first_prefix:
            candidate_starts.update(positions)

    for i in candidate_starts:
        if i + window > len(words):
            continue
        candidate = " ".join(words[i:i + window])
        ratio = SequenceMatcher(None, candidate, skill_n).ratio()
        if ratio >= threshold:
            return True
    return False


def extract_skills(text: str, skill_pool=None):
    """Returns the subset of skills (from skill_pool, default = full taxonomy)
    that are present in `text`."""
    if skill_pool is None:
        skill_pool = ALL_SKILLS_FLAT
    text_norm = _normalize_skill(clean_text(text))
    words = text_norm.split()
    word_index = _build_word_index(words)
    found = [
        s for s in skill_pool
        if fuzzy_skill_match(s, text_norm, word_index=word_index, words=words)
    ]
    return found


def detect_domain(text: str) -> str:
    """Lightweight domain classifier via skill-keyword voting -- used to
    scope skill matching to the most relevant taxonomy section."""
    text_norm = _normalize_skill(clean_text(text))
    scores = {}
    for domain, cats in SKILL_TAXONOMY.items():
        pool = cats["core"] + cats["advanced"] + cats["tools"]
        scores[domain] = sum(1 for s in pool if fuzzy_skill_match(s, text_norm))
    return max(scores, key=scores.get)


def ngram_overlap(resume_text: str, jd_text: str, n: int = 2) -> float:
    """Jaccard overlap of n-grams between resume and JD (captures phrase-level
    similarity beyond single keywords, e.g. 'machine learning' as a unit)."""
    r_tokens = tokenize_and_lemmatize(resume_text)
    j_tokens = tokenize_and_lemmatize(jd_text)

    def ngrams(tokens, n):
        return set(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

    r_ng, j_ng = ngrams(r_tokens, n), ngrams(j_tokens, n)
    if not r_ng or not j_ng:
        return 0.0
    inter = len(r_ng & j_ng)
    union = len(r_ng | j_ng)
    return inter / union if union else 0.0


def extract_pair_features(resume_text: str, jd_text: str, tfidf_vectorizer=None):
    """
    Builds the full engineered feature dict for one (resume, jd) pair.
    If a fitted tfidf_vectorizer is passed, includes cosine similarity;
    otherwise that key is omitted (caller can compute it separately).
    """
    domain = detect_domain(jd_text)
    pool = SKILL_TAXONOMY[domain]["core"] + SKILL_TAXONOMY[domain]["advanced"] + \
        SKILL_TAXONOMY[domain]["tools"] + SKILL_TAXONOMY[domain]["soft"]

    jd_skills = extract_skills(jd_text, skill_pool=pool)
    resume_skills_full = extract_skills(resume_text, skill_pool=ALL_SKILLS_FLAT)
    resume_skills_in_domain = extract_skills(resume_text, skill_pool=pool)

    matched = sorted(set(jd_skills) & set(resume_skills_in_domain))
    missing = sorted(set(jd_skills) - set(resume_skills_in_domain))
    extra = sorted(set(resume_skills_full) - set(jd_skills))

    skill_overlap_ratio = len(matched) / max(1, len(jd_skills))

    resume_years = extract_years_of_experience(resume_text)
    jd_years = extract_years_of_experience(jd_text)
    years_ratio = min(1.5, resume_years / jd_years) if jd_years > 0 else 1.0

    resume_degree = extract_max_degree_level(resume_text)
    jd_degree = extract_max_degree_level(jd_text)
    degree_met = 1.0 if (jd_degree == 0 or resume_degree >= jd_degree) else 0.0

    bigram_overlap = ngram_overlap(resume_text, jd_text, n=2)
    unigram_overlap = ngram_overlap(resume_text, jd_text, n=1)

    features = {
        "domain": domain,
        "skill_overlap_ratio": skill_overlap_ratio,
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra[:15],
        "n_matched_skills": len(matched),
        "n_required_skills": len(jd_skills),
        "resume_years": resume_years,
        "jd_years": jd_years,
        "years_ratio": years_ratio,
        "resume_degree_level": resume_degree,
        "jd_degree_level": jd_degree,
        "degree_met": degree_met,
        "bigram_overlap": bigram_overlap,
        "unigram_overlap": unigram_overlap,
        "resume_length": len(resume_text.split()),
        "jd_length": len(jd_text.split()),
    }

    if tfidf_vectorizer is not None:
        from sklearn.metrics.pairwise import cosine_similarity
        r_clean = preprocess_for_tfidf(resume_text)
        j_clean = preprocess_for_tfidf(jd_text)
        vecs = tfidf_vectorizer.transform([r_clean, j_clean])
        sim = cosine_similarity(vecs[0], vecs[1])[0][0]
        features["tfidf_cosine_similarity"] = float(sim)

    return features


# The ordered numeric feature columns used by the supervised classifier.
NUMERIC_FEATURE_COLUMNS = [
    "tfidf_cosine_similarity",
    "skill_overlap_ratio",
    "years_ratio",
    "degree_met",
    "bigram_overlap",
    "unigram_overlap",
    "n_matched_skills",
    "n_required_skills",
]
