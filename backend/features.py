"""
features.py
-----------
Shared feature-extraction helpers used by both train_model.py and app.py,
so the exact same logic that built the training data is used at prediction
time.

STRUCTURED_FIELDS are booleans the user/analyst provides directly (things
you can usually tell from how a posting was set up). DERIVED_NUMERIC_FIELDS
are computed automatically from the free-text content of the posting.
"""

import re

# Fields the caller supplies directly (0/1)
STRUCTURED_FIELDS = [
    "has_company_logo",
    "has_questions",
    "telecommuting",
    "has_salary_range",
    "personal_email_domain",
    "requires_upfront_payment",
]

# Fields computed from the posting text
DERIVED_NUMERIC_FIELDS = [
    "word_count",
    "exclamation_count",
    "urgent_keyword_count",
    "money_keyword_count",
    "vague_requirements",
]

ALL_NUMERIC_FIELDS = STRUCTURED_FIELDS + DERIVED_NUMERIC_FIELDS

TEXT_FIELDS = ["job_title", "company_profile", "description", "requirements", "benefits"]

URGENT_WORDS = [
    "urgent", "immediately", "immediate start", "act now", "apply now",
    "limited spots", "limited positions", "hurry", "asap", "don't wait",
    "today only", "act fast", "right away",
]

MONEY_WORDS = [
    "earn", "guaranteed", "guarantee", "cash", "income", "\\$\\$\\$",
    "per week", "per day", "no experience", "easy money", "unlimited earning",
    "financial freedom", "be your own boss", "work from home", "wire transfer",
    "processing fee", "registration fee", "starter kit",
]

FREE_EMAIL_DOMAINS = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com"]


def combine_text(job_title="", company_profile="", description="", requirements="", benefits=""):
    """Concatenates all free-text fields into one blob for the vectorizer."""
    parts = [job_title or "", company_profile or "", description or "", requirements or "", benefits or ""]
    return " \n ".join(p.strip() for p in parts if p and p.strip())


def _count_occurrences(text, phrases):
    text_lower = text.lower()
    total = 0
    for phrase in phrases:
        total += len(re.findall(phrase, text_lower))
    return total


def compute_derived_features(text: str, requirements: str = "") -> dict:
    """Computes the DERIVED_NUMERIC_FIELDS from raw posting text."""
    text = text or ""
    word_count = len(text.split())
    exclamation_count = text.count("!")
    urgent_keyword_count = _count_occurrences(text, URGENT_WORDS)
    money_keyword_count = _count_occurrences(text, MONEY_WORDS)
    req_word_count = len((requirements or "").split())
    vague_requirements = 1 if req_word_count < 8 else 0

    return {
        "word_count": word_count,
        "exclamation_count": exclamation_count,
        "urgent_keyword_count": urgent_keyword_count,
        "money_keyword_count": money_keyword_count,
        "vague_requirements": vague_requirements,
    }


def build_feature_row(payload: dict) -> dict:
    """Takes a raw API payload (text fields + structured booleans) and
    returns a single flat dict ready to become one row of the model's
    input DataFrame (a 'text' column plus all numeric columns)."""
    text = combine_text(
        payload.get("job_title", ""),
        payload.get("company_profile", ""),
        payload.get("description", ""),
        payload.get("requirements", ""),
        payload.get("benefits", ""),
    )
    derived = compute_derived_features(text, payload.get("requirements", ""))

    row = {"text": text}
    for f in STRUCTURED_FIELDS:
        row[f] = int(bool(payload.get(f, 0)))
    row.update(derived)
    return row
