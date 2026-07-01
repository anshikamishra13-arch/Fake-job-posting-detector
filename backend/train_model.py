"""
train_model.py
---------------
Generates a synthetic (but realistically-shaped) dataset of job postings —
some legitimate, some scams — and trains a hybrid model that combines:
  - TF-IDF over the posting's free text (title, company profile,
    description, requirements, benefits)
  - a handful of structured/derived numeric signals (upfront payment
    requests, personal email domains, urgency language, etc.)

In a real project, swap generate_synthetic_data() for a loader over actual
labeled postings (e.g. the public Kaggle "Real or Fake Job Postings"
dataset), keeping the same column names.

Run:
    python train_model.py
Produces (in model/):
    fraud_pipeline.pkl   - full sklearn Pipeline (features + classifier)
    metrics.json         - evaluation metrics + top predictive words/signals
    config.json          - field names the API/frontend need to know about
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import ALL_NUMERIC_FIELDS, STRUCTURED_FIELDS, combine_text, compute_derived_features

RANDOM_STATE = 42
N_SAMPLES = 6000
FAKE_RATE = 0.18  # fake postings are a meaningful minority, not ultra-rare

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Text building blocks
# ---------------------------------------------------------------------------
LEGIT_TITLES = [
    "Senior Software Engineer", "Marketing Coordinator", "Registered Nurse",
    "Accounts Payable Specialist", "Customer Support Representative",
    "Data Analyst", "Warehouse Associate", "Executive Assistant",
    "Mechanical Engineer", "Product Manager", "HR Generalist",
    "Retail Store Manager", "Graphic Designer", "IT Support Technician",
]

FAKE_TITLES = [
    "Work From Home - Earn $5000/Week!!!", "URGENT: Data Entry Clerk Needed Immediately",
    "Easy Money - No Experience Required", "Mystery Shopper - Get Paid Today",
    "Package Reshipping Agent - Work From Anywhere", "Online Typing Job - $$$ Guaranteed",
    "Immediate Hire - Personal Assistant (Remote)", "Be Your Own Boss - Unlimited Earning Potential",
    "Payment Processing Agent - Flexible Hours", "Secret Shopper Program - Cash Daily",
]

LEGIT_PROFILES = [
    "Founded in 2005, our company has grown into a regional leader in logistics and "
    "supply chain services, employing over 400 people across three states.",
    "We are a mid-sized healthcare provider committed to delivering quality patient "
    "care across our network of clinics.",
    "Our engineering team builds software used by thousands of small businesses "
    "every day, and we're proud of our collaborative, low-ego culture.",
    "We're a family-owned retail chain that has served this community for over "
    "twenty years and is now expanding into e-commerce.",
]

FAKE_PROFILES = [
    "We are a growing company in the finance industry looking for motivated individuals.",
    "Our organization partners with international clients to deliver fast, flexible work opportunities.",
    "A leading online enterprise seeking driven self-starters ready to earn from day one.",
    "",  # scams often skip a real company profile entirely
]

LEGIT_DESC_SENTENCES = [
    "You will collaborate with cross-functional teams to deliver projects on schedule.",
    "This role reports to the department manager and works closely with three other team members.",
    "Day-to-day responsibilities include preparing reports, coordinating schedules, and supporting client requests.",
    "We're looking for someone who communicates clearly and can manage competing priorities.",
    "The position is based at our main office with occasional travel to regional sites.",
    "You'll participate in weekly planning meetings and contribute to quarterly performance reviews.",
]

FAKE_DESC_SENTENCES = [
    "No experience necessary, we provide full training and you can start earning immediately!",
    "Work just a few hours a day from the comfort of your home and earn unlimited income!",
    "This is a limited opportunity, apply now before spots fill up!",
    "You will receive payments and simply forward a portion to our overseas partners.",
    "All you need is a computer and internet connection to get started today!",
    "Contact us right away, this offer will not last, act fast to secure your spot!",
]

LEGIT_REQ_SENTENCES = [
    "Bachelor's degree in a related field or equivalent experience required.",
    "3+ years of relevant experience preferred.",
    "Strong written and verbal communication skills.",
    "Proficiency with common office and industry-specific software.",
    "Must be able to pass a standard background check.",
]

FAKE_REQ_SENTENCES = [
    "No experience necessary.",
    "Must have computer and internet access.",
    "Anyone can apply.",
]

LEGIT_BENEFITS = [
    "We offer competitive salary, medical/dental/vision insurance, a 401(k) match, and paid time off.",
    "Benefits include health coverage, professional development budget, and hybrid work flexibility.",
    "Comprehensive benefits package including retirement plan and generous PTO.",
]

FAKE_BENEFITS = [
    "Flexible hours, unlimited earning potential, work from anywhere in the world!",
    "Get paid daily, no boss, no commute, financial freedom awaits!",
    "",
]


def _join_sentences(rng, pool, k_range=(2, 4)):
    k = rng.integers(k_range[0], k_range[1] + 1)
    picks = rng.choice(pool, size=k, replace=True)
    return " ".join(picks)


def generate_synthetic_data(n_samples=N_SAMPLES, fake_rate=FAKE_RATE, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n_fake = int(n_samples * fake_rate)
    n_legit = n_samples - n_fake

    rows = []

    for _ in range(n_legit):
        title = rng.choice(LEGIT_TITLES)
        profile = rng.choice(LEGIT_PROFILES)
        description = _join_sentences(rng, LEGIT_DESC_SENTENCES)
        requirements = _join_sentences(rng, LEGIT_REQ_SENTENCES, (2, 3))
        benefits = rng.choice(LEGIT_BENEFITS) if rng.random() < 0.8 else ""

        rows.append({
            "job_title": title, "company_profile": profile, "description": description,
            "requirements": requirements, "benefits": benefits,
            "has_company_logo": int(rng.random() < 0.85),
            "has_questions": int(rng.random() < 0.6),
            "telecommuting": int(rng.random() < 0.25),
            "has_salary_range": int(rng.random() < 0.5),
            "personal_email_domain": int(rng.random() < 0.05),
            "requires_upfront_payment": int(rng.random() < 0.01),
            "label": 0,
        })

    for _ in range(n_fake):
        title = rng.choice(FAKE_TITLES)
        profile = rng.choice(FAKE_PROFILES)
        description = _join_sentences(rng, FAKE_DESC_SENTENCES)
        requirements = rng.choice(FAKE_REQ_SENTENCES)
        benefits = rng.choice(FAKE_BENEFITS)

        rows.append({
            "job_title": title, "company_profile": profile, "description": description,
            "requirements": requirements, "benefits": benefits,
            "has_company_logo": int(rng.random() < 0.15),
            "has_questions": int(rng.random() < 0.15),
            "telecommuting": int(rng.random() < 0.85),
            "has_salary_range": int(rng.random() < 0.2),
            "personal_email_domain": int(rng.random() < 0.7),
            "requires_upfront_payment": int(rng.random() < 0.4),
            "label": 1,
        })

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Build the combined "text" column + derived numeric features, exactly
    # the way the API will at prediction time.
    text_col = []
    derived_rows = []
    for _, r in df.iterrows():
        text = combine_text(r["job_title"], r["company_profile"], r["description"], r["requirements"], r["benefits"])
        text_col.append(text)
        derived_rows.append(compute_derived_features(text, r["requirements"]))

    df["text"] = text_col
    derived_df = pd.DataFrame(derived_rows)
    df = pd.concat([df, derived_df], axis=1)

    return df


def main():
    print(f"Generating {N_SAMPLES} synthetic job postings (~{FAKE_RATE:.0%} fake)...")
    df = generate_synthetic_data()

    feature_cols = ["text"] + ALL_NUMERIC_FIELDS
    X = df[feature_cols]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(max_features=400, ngram_range=(1, 2), stop_words="english"), "text"),
            ("num", StandardScaler(), ALL_NUMERIC_FIELDS),
        ]
    )

    pipeline = Pipeline(steps=[
        ("features", preprocessor),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=RANDOM_STATE)),
    ])

    print("Training pipeline (TF-IDF + structured signals + logistic regression)...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("\n--- Evaluation ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC AUC: {auc:.4f}")
    print(f"Confusion matrix: {cm}")

    # Global top predictive words/signals (for reference / the metrics view)
    feature_names = pipeline.named_steps["features"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_[0]
    ranked = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)
    top_signals = [{"feature": name, "weight": round(float(w), 4)} for name, w in ranked[:20]]

    joblib.dump(pipeline, os.path.join(MODEL_DIR, "fraud_pipeline.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(
            {
                "roc_auc": auc,
                "confusion_matrix": cm,
                "classification_report": report,
                "top_signals": top_signals,
                "n_samples": N_SAMPLES,
                "fake_rate": FAKE_RATE,
            },
            f,
            indent=2,
        )

    with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
        json.dump(
            {
                "structured_fields": STRUCTURED_FIELDS,
                "numeric_fields": ALL_NUMERIC_FIELDS,
                "text_fields": ["job_title", "company_profile", "description", "requirements", "benefits"],
            },
            f,
            indent=2,
        )

    print(f"\nSaved model artifacts to: {MODEL_DIR}")


if __name__ == "__main__":
    main()
