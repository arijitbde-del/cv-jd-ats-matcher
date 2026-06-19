"""
Skill taxonomy across job domains.
Used for: synthetic data generation, skill-overlap feature engineering,
and the 'matched / missing skills' insight shown in the frontend.
"""

SKILL_TAXONOMY = {
    "data_science": {
        "core": ["python", "machine learning", "deep learning", "statistics",
                 "data analysis", "pandas", "numpy", "scikit-learn", "sql"],
        "advanced": ["tensorflow", "pytorch", "nlp", "computer vision",
                     "feature engineering", "model deployment", "mlops",
                     "a/b testing", "time series analysis", "xgboost"],
        "tools": ["jupyter", "tableau", "power bi", "spark", "airflow",
                  "docker", "git", "aws sagemaker", "databricks"],
        "soft": ["data storytelling", "stakeholder management", "research design"],
    },
    "software_engineering": {
        "core": ["python", "java", "javascript", "git", "rest api",
                 "object oriented design", "data structures", "algorithms"],
        "advanced": ["microservices", "system design", "ci/cd", "kubernetes",
                     "docker", "distributed systems", "design patterns",
                     "unit testing", "tdd", "graphql"],
        "tools": ["react", "node.js", "spring boot", "django", "postgresql",
                  "mongodb", "redis", "jenkins", "aws", "terraform"],
        "soft": ["code review", "agile", "technical documentation"],
    },
    "marketing": {
        "core": ["seo", "content marketing", "social media marketing",
                 "google analytics", "campaign management", "branding"],
        "advanced": ["marketing automation", "growth hacking", "conversion optimization",
                     "marketing attribution", "customer segmentation", "ppc"],
        "tools": ["hubspot", "salesforce", "mailchimp", "google ads",
                  "facebook ads manager", "semrush", "canva"],
        "soft": ["copywriting", "brand storytelling", "cross functional collaboration"],
    },
    "finance": {
        "core": ["financial modeling", "excel", "valuation", "budgeting",
                 "financial reporting", "forecasting", "accounting"],
        "advanced": ["risk management", "investment analysis", "m&a",
                     "derivatives", "portfolio management", "financial planning"],
        "tools": ["bloomberg terminal", "sap", "quickbooks", "power bi",
                  "vba", "sql"],
        "soft": ["stakeholder communication", "regulatory compliance"],
    },
    "hr": {
        "core": ["recruitment", "talent acquisition", "onboarding",
                 "employee relations", "performance management", "hris"],
        "advanced": ["compensation and benefits", "workforce planning",
                     "organizational development", "diversity and inclusion"],
        "tools": ["workday", "greenhouse", "linkedin recruiter", "bamboohr"],
        "soft": ["conflict resolution", "interviewing", "coaching"],
    },
    "product_management": {
        "core": ["product strategy", "roadmapping", "user research",
                 "agile", "scrum", "stakeholder management", "prioritization"],
        "advanced": ["a/b testing", "product analytics", "go to market strategy",
                     "competitive analysis", "pricing strategy"],
        "tools": ["jira", "confluence", "figma", "amplitude", "mixpanel", "notion"],
        "soft": ["cross functional leadership", "storytelling", "negotiation"],
    },
}

DEGREES = [
    "Bachelor of Technology", "Bachelor of Science", "Bachelor of Engineering",
    "Master of Science", "Master of Business Administration", "Master of Technology",
    "Bachelor of Commerce", "Doctor of Philosophy",
]

DEGREE_LEVEL = {
    "Bachelor of Technology": 1, "Bachelor of Science": 1, "Bachelor of Engineering": 1,
    "Bachelor of Commerce": 1, "Master of Science": 2, "Master of Business Administration": 2,
    "Master of Technology": 2, "Doctor of Philosophy": 3,
}

JOB_TITLES = {
    "data_science": ["Data Scientist", "Machine Learning Engineer", "Data Analyst",
                      "ML Research Engineer", "Applied Scientist"],
    "software_engineering": ["Software Engineer", "Backend Developer", "Full Stack Developer",
                              "Senior Software Engineer", "DevOps Engineer"],
    "marketing": ["Marketing Manager", "Digital Marketing Specialist", "Growth Marketer",
                  "SEO Specialist", "Content Marketing Manager"],
    "finance": ["Financial Analyst", "Investment Banking Associate", "FP&A Manager",
                "Risk Analyst", "Finance Manager"],
    "hr": ["HR Manager", "Talent Acquisition Specialist", "HR Business Partner",
           "Recruiter", "People Operations Manager"],
    "product_management": ["Product Manager", "Senior Product Manager", "Associate Product Manager",
                            "Technical Product Manager", "Group Product Manager"],
}

ALL_SKILLS_FLAT = sorted({
    skill
    for domain in SKILL_TAXONOMY.values()
    for category in domain.values()
    for skill in category
})
