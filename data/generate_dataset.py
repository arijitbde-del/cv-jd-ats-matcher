"""
Generates synthetic (resume, job_description, label, match_score) pairs.

Design rationale:
- Real ATS training data (resume <-> JD <-> hire outcome) is not publicly
  available at scale, and using an LLM to generate it would violate the
  "pure ML, no LLM" constraint for the system itself. So we generate data
  programmatically from a hand-built skill taxonomy + templates, which
  also means we know the ground-truth overlap and can derive a defensible
  match_score and binary label rather than guessing one.
- We deliberately create THREE overlap regimes (high / medium / low) so the
  supervised classifier sees a realistic spread rather than only easy cases.
"""
import random
import json
import sys
import os

sys.path.append(os.path.dirname(__file__))
from skill_taxonomy import SKILL_TAXONOMY, DEGREES, DEGREE_LEVEL, JOB_TITLES

random.seed(42)

CITIES = ["Bengaluru", "Mumbai", "Pune", "Hyderabad", "Delhi", "Gurugram",
          "Chennai", "Kolkata", "Remote", "New York", "London", "Singapore"]

COMPANY_PREFIXES = ["Nimbus", "Vertex", "Quanta", "Orbit", "Lumen", "Atlas",
                     "Helix", "Cobalt", "Pioneer", "Strato", "Echo", "Forge"]
COMPANY_SUFFIXES = ["Tech", "Systems", "Labs", "Solutions", "Analytics",
                     "Dynamics", "Works", "Group", "Networks"]

ACTION_VERBS = ["Led", "Built", "Designed", "Implemented", "Optimized",
                "Managed", "Developed", "Drove", "Launched", "Architected",
                "Streamlined", "Delivered", "Spearheaded", "Coordinated"]

IMPACT_PHRASES = [
    "resulting in a {pct}% improvement in efficiency",
    "reducing costs by {pct}%",
    "increasing revenue by {pct}%",
    "improving accuracy by {pct} percentage points",
    "cutting turnaround time by {pct}%",
    "boosting customer satisfaction by {pct}%",
]


def random_company():
    return f"{random.choice(COMPANY_PREFIXES)} {random.choice(COMPANY_SUFFIXES)}"


def sample_skills(domain, n_core, n_advanced, n_tools, n_soft=0):
    pool = SKILL_TAXONOMY[domain]
    skills = []
    skills += random.sample(pool["core"], min(n_core, len(pool["core"])))
    skills += random.sample(pool["advanced"], min(n_advanced, len(pool["advanced"])))
    skills += random.sample(pool["tools"], min(n_tools, len(pool["tools"])))
    if n_soft:
        skills += random.sample(pool["soft"], min(n_soft, len(pool["soft"])))
    return skills


def make_job_description(domain):
    title = random.choice(JOB_TITLES[domain])
    company = random_company()
    years = random.choice([1, 2, 3, 4, 5, 6, 8])
    required = sample_skills(domain, n_core=5, n_advanced=4, n_tools=3, n_soft=1)
    degree = random.choice(DEGREES)

    bullets = [
        f"{random.randint(years, years+3)}+ years of experience in {title.lower()} or related roles",
        f"Strong proficiency in {', '.join(required[:6])}",
        f"Experience with {', '.join(required[6:])}" if len(required) > 6 else f"Familiarity with {required[-1]}",
        f"{degree} in a related field or equivalent practical experience",
        "Excellent communication and collaboration skills",
        "Ability to work in a fast-paced, cross-functional environment",
    ]

    jd_text = (
        f"{company} is hiring a {title}.\n\n"
        f"About the role: We are looking for an experienced {title} to join our team "
        f"in {random.choice(CITIES)}. You will work closely with cross-functional "
        f"teams to deliver impactful solutions.\n\n"
        f"Requirements:\n- " + "\n- ".join(bullets) + "\n\n"
        f"Nice to have: experience with {random.choice(required)} and a track record "
        f"of delivering measurable business impact."
    )

    return {
        "title": title,
        "domain": domain,
        "text": jd_text,
        "required_skills": required,
        "min_years": years,
        "min_degree_level": DEGREE_LEVEL[degree],
    }


def make_resume(domain, overlap_regime, jd_required_skills, jd_years, jd_degree_level):
    """
    overlap_regime in {"high", "medium", "low"} controls how closely the
    candidate's skills/experience/education matches the JD -- this is what
    gives us a genuine ground-truth label instead of an arbitrary one.
    """
    name = f"Candidate_{random.randint(10000,99999)}"
    title_pool = JOB_TITLES[domain]

    if overlap_regime == "high":
        n_match = random.randint(max(1, len(jd_required_skills) - 2), len(jd_required_skills))
        years = jd_years + random.choice([0, 1, 2])
        degree_level = jd_degree_level + random.choice([0, 0, 1])
        cross_domain_noise = 0
    elif overlap_regime == "medium":
        n_match = random.randint(3, max(3, len(jd_required_skills) - 2))
        years = max(0, jd_years - random.choice([0, 1, 2]))
        degree_level = max(1, jd_degree_level - random.choice([0, 1]))
        cross_domain_noise = random.randint(1, 3)
    else:  # low
        n_match = random.randint(0, 2)
        years = max(0, jd_years - random.choice([2, 3, 4]))
        degree_level = max(1, jd_degree_level - random.choice([0, 1, 2]))
        cross_domain_noise = random.randint(3, 6)

    n_match = min(n_match, len(jd_required_skills))
    matched_skills = random.sample(jd_required_skills, n_match) if n_match > 0 else []

    extra_same_domain = sample_skills(domain, n_core=2, n_advanced=2, n_tools=2)
    other_domains = [d for d in SKILL_TAXONOMY if d != domain]
    noise_skills = []
    for _ in range(cross_domain_noise):
        nd = random.choice(other_domains)
        cat = random.choice(["core", "advanced", "tools"])
        noise_skills.append(random.choice(SKILL_TAXONOMY[nd][cat]))

    resume_skills = list(set(matched_skills + extra_same_domain + noise_skills))
    random.shuffle(resume_skills)

    degree = [d for d, lvl in DEGREE_LEVEL.items() if lvl == min(degree_level, 3)]
    degree = random.choice(degree) if degree else random.choice(DEGREES)

    num_jobs = max(1, min(4, years // 2 + 1))
    experience_lines = []
    for i in range(num_jobs):
        role_title = random.choice(title_pool) if overlap_regime != "low" else random.choice(
            JOB_TITLES[random.choice(other_domains)] if cross_domain_noise > 2 else title_pool
        )
        comp = random_company()
        verb = random.choice(ACTION_VERBS)
        skill_mention = random.choice(resume_skills) if resume_skills else "core tools"
        impact = random.choice(IMPACT_PHRASES).format(pct=random.randint(8, 65))
        experience_lines.append(
            f"{role_title} | {comp} | {2024 - sum([2]*i) - random.randint(0,1)}\n"
            f"{verb} initiatives using {skill_mention}, {impact}."
        )

    summary = (
        f"{title_pool[0] if overlap_regime=='high' else random.choice(title_pool)} with "
        f"{years} years of experience. Skilled in {', '.join(resume_skills[:5])}."
    )

    resume_text = (
        f"{name}\n{random.choice(CITIES)}\n\n"
        f"Summary:\n{summary}\n\n"
        f"Education:\n{degree}\n\n"
        f"Experience:\n" + "\n\n".join(experience_lines) + "\n\n"
        f"Skills:\n{', '.join(resume_skills)}"
    )

    return {
        "name": name,
        "text": resume_text,
        "skills": resume_skills,
        "years": years,
        "degree_level": degree_level,
        "matched_skills_count": len(matched_skills),
    }


def compute_ground_truth_score(resume, jd):
    """
    Deterministic ground-truth score used ONLY to derive training labels.
    This is intentionally a different (simpler) formula than what the
    trained model will learn -- the model has to learn the relationship
    from features, not have the formula handed to it.
    """
    skill_overlap = resume["matched_skills_count"] / max(1, len(jd["required_skills"]))
    years_ratio = min(1.5, resume["years"] / max(1, jd["min_years"]))
    years_score = min(1.0, years_ratio)
    degree_score = 1.0 if resume["degree_level"] >= jd["min_degree_level"] else 0.5

    score = 0.6 * skill_overlap + 0.25 * years_score + 0.15 * degree_score
    score = max(0.0, min(1.0, score + random.uniform(-0.05, 0.05)))  # small noise
    return score


def generate_dataset(n_per_domain=220):
    rows = []
    domains = list(SKILL_TAXONOMY.keys())
    regimes = ["high"] * 4 + ["medium"] * 4 + ["low"] * 2  # weighted sampling

    for domain in domains:
        for _ in range(n_per_domain):
            jd = make_job_description(domain)
            regime = random.choice(regimes)
            resume = make_resume(domain, regime, jd["required_skills"],
                                  jd["min_years"], jd["min_degree_level"])
            gt_score = compute_ground_truth_score(resume, jd)
            label = 1 if gt_score >= 0.55 else 0

            rows.append({
                "resume_text": resume["text"],
                "jd_text": jd["text"],
                "domain": domain,
                "regime": regime,
                "match_score": round(gt_score, 4),
                "label": label,
            })
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    data = generate_dataset(n_per_domain=220)
    out_path = os.path.join(os.path.dirname(__file__), "resume_jd_dataset.json")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=1)
    print(f"Generated {len(data)} resume-JD pairs -> {out_path}")
    pos = sum(r["label"] for r in data)
    print(f"Positive (match) labels: {pos} ({pos/len(data)*100:.1f}%)")
