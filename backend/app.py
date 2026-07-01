"""
app.py
------
Flask API that serves the trained fake-job-posting detector.

Endpoints:
    GET  /api/health   -> basic health check
    GET  /api/metrics   -> evaluation metrics + globally top predictive signals
    GET  /api/config    -> field names the frontend needs to build its form
    POST /api/predict   -> score a single job posting

Run:
    python app.py
Then open the app in a browser and it will serve the frontend from the same origin.
"""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

try:
    from .features import TEXT_FIELDS, build_feature_row
except ImportError:  # pragma: no cover - fallback for direct execution
    from features import TEXT_FIELDS, build_feature_row

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
FRONTEND_DIR = BASE_DIR.parent / "Frontend"

app = Flask(__name__)
CORS(app)

LOW_MAX = 0.30
MEDIUM_MAX = 0.65

NICE_NAMES = {
    "num__has_company_logo": "Has company logo",
    "num__has_questions": "Has screening questions",
    "num__telecommuting": "Fully remote",
    "num__has_salary_range": "Salary range listed",
    "num__personal_email_domain": "Personal email domain (gmail/yahoo/etc.)",
    "num__requires_upfront_payment": "Asks for upfront payment",
    "num__word_count": "Total posting length",
    "num__exclamation_count": "Exclamation marks used",
    "num__urgent_keyword_count": "Urgency language",
    "num__money_keyword_count": "Money/earnings language",
    "num__vague_requirements": "Vague or missing requirements",
}


def _load_model_artifacts():
    model_candidates = [
        MODEL_DIR / "fraud_pipeline.pkl",
        MODEL_DIR / "fraud_pipeline (3).pkl",
    ]
    model_path = next((p for p in model_candidates if p.exists()), None)
    config_path = MODEL_DIR / "config.json"
    if not config_path.exists():
        legacy_config = MODEL_DIR / "config (3).json"
        if legacy_config.exists():
            config_path = legacy_config

    if model_path is None:
        print("Model artifact not found; training a new one...")
        try:
            from .train_model import main as train_main
        except ImportError:  # pragma: no cover - fallback for direct execution
            from train_model import main as train_main

        train_main()
        model_path = MODEL_DIR / "fraud_pipeline.pkl"

    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["features"]
    classifier = pipeline.named_steps["clf"]
    feature_names_out = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]

    with open(MODEL_DIR / "metrics.json") as f:
        metrics = json.load(f)

    with open(config_path) as f:
        config = json.load(f)

    return pipeline, preprocessor, feature_names_out, coefs, metrics, config


pipeline, preprocessor, FEATURE_NAMES_OUT, COEFS, METRICS, CONFIG = _load_model_artifacts()


def nice_name(raw_name: str) -> str:
    if raw_name in NICE_NAMES:
        return NICE_NAMES[raw_name]
    if raw_name.startswith("tfidf__"):
        word = raw_name.replace("tfidf__", "")
        return f'mentions "{word}"'
    return raw_name


def risk_band(score: float) -> str:
    if score < LOW_MAX:
        return "low"
    if score < MEDIUM_MAX:
        return "medium"
    return "high"


def score_posting(payload: dict):
    row = build_feature_row(payload)
    df = pd.DataFrame([row])

    proba = float(pipeline.predict_proba(df)[0, 1])

    X_transformed = preprocessor.transform(df)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    contributions = X_transformed[0] * COEFS

    ranked_idx = sorted(range(len(contributions)), key=lambda i: abs(contributions[i]), reverse=True)
    top_signals = []
    for i in ranked_idx:
        if abs(contributions[i]) < 1e-4:
            continue
        top_signals.append({
            "feature": nice_name(FEATURE_NAMES_OUT[i]),
            "impact": round(float(contributions[i]), 4),
        })
        if len(top_signals) >= 6:
            break

    return {
        "fraud_probability": round(proba, 4),
        "is_fake": bool(proba >= MEDIUM_MAX),
        "risk_band": risk_band(proba),
        "top_signals": top_signals,
    }


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": pipeline is not None})


@app.route("/api/metrics", methods=["GET"])
def metrics():
    return jsonify(METRICS)


@app.route("/api/config", methods=["GET"])
def config():
    return jsonify(CONFIG)


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}

    has_any_text = any((payload.get(f) or "").strip() for f in TEXT_FIELDS)
    if not has_any_text:
        return jsonify({"error": "Provide at least one text field (job_title, description, etc.)"}), 400

    try:
        result = score_posting(payload)
    except Exception as e:
        return jsonify({"error": f"Could not score posting: {e}"}), 400

    return jsonify(result)


@app.route("/", defaults={"path": "index.html"})
@app.route("/<path:path>")
def serve_frontend(path):
    if path.startswith("api/") or path == "api":
        return jsonify({"error": "Not found"}), 404

    safe_path = path.replace("..", "")
    if safe_path in {"", ".", "index.html"}:
        safe_path = "index.html"

    full_path = (FRONTEND_DIR / safe_path).resolve()
    if not str(full_path).startswith(str(FRONTEND_DIR.resolve())):
        return jsonify({"error": "Invalid path"}), 400

    if full_path.is_file():
        return send_from_directory(FRONTEND_DIR, safe_path)

    return send_from_directory(FRONTEND_DIR, "index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5001")), debug=False)
