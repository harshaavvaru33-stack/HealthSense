
"""HealthSense - Smart Medical Text Classification using NLP.

Educational B.Tech project prototype. This application is not a diagnostic tool.
Run from the project root with: streamlit run streamlit_app.py
"""
from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ------------------------------ PAGE CONFIG ------------------------------
st.set_page_config(
    page_title="HealthSense | Medical Text Classification",
    page_icon="ðŸ©º",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "healthsense_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
EVALUATION_PATH = MODEL_DIR / "evaluation_results.pkl"


# ------------------------------ MEDICAL THEME -----------------------------
# HealthSense | Modern Clinical UI | Navy + Emerald + Mint + Gold

CUSTOM_CSS = """
<style>


/* =========================================================
   1. COLOUR PALETTE
========================================================= */

:root {
    --hs-navy: #12364A;
    --hs-navy-dark: #0C293B;
    --hs-blue: #245A78;
    --hs-teal: #0E9384;
    --hs-teal-dark: #08776D;
    --hs-teal-light: #DDF3EE;

    --hs-mint: #E9F6F2;
    --hs-bg: #E8F0F2;
    --hs-white: #FFFFFF;

    --hs-text: #243B49;
    --hs-muted: #718491;
    --hs-border: #DCE7EC;

    --hs-gold: #E5AD59;
    --hs-success: #E8F5ED;
    --hs-warning: #FFF5E4;
    --hs-danger: #FCECEC;

    --hs-shadow:
        0 5px 18px rgba(18, 54, 74, 0.055);

    --hs-shadow-hover:
        0 12px 26px rgba(18, 54, 74, 0.11);

    --hs-radius: 14px;
}


/* =========================================================
   2. GLOBAL PAGE DESIGN
========================================================= */

.stApp {
    background:
        radial-gradient(ellipse at 8% 5%, rgba(31, 137, 132, .10), transparent 31%),
        radial-gradient(ellipse at 92% 18%, rgba(49, 104, 139, .10), transparent 29%),
        linear-gradient(135deg, #E7EFF2 0%, #EAF2F1 48%, #E2ECEF 100%);
    background-attachment: fixed;
    color: var(--hs-text);
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stHeader"] {
    background: rgba(231, 239, 242, 0.90);
    backdrop-filter: blur(10px);
}

.block-container {
    max-width: 1280px;
    padding: 1.35rem clamp(.8rem, 3vw, 2rem) 2.8rem;
}

html, body, [class*="css"] {
    font-family: Arial, Helvetica, sans-serif;
}

h1, h2, h3, h4, h5, h6 {
    color: var(--hs-navy) !important;
    letter-spacing: -0.025em;
}

p, li, label {
    color: var(--hs-text);
    line-height: 1.65;
}

[data-testid="stCaptionContainer"] p {
    color: var(--hs-muted) !important;
    font-size: .84rem;
}

::selection {
    background: #BCE9DF;
    color: var(--hs-navy-dark);
}


/* =========================================================
   3. TOP HEADER / BRAND
========================================================= */

.hs-header {
    position: relative;
    overflow: hidden;

    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.2rem;

    background:
        linear-gradient(
            115deg,
            var(--hs-navy-dark),
            var(--hs-navy) 65%,
            #1A5364
        );

    color: white;
    padding: 1.5rem 1.7rem;

    border-radius: 16px;
    border-bottom: 4px solid var(--hs-teal);

    margin-bottom: 1.15rem;

    box-shadow:
        0 8px 24px rgba(12, 41, 59, .13);

    animation: hs-header-enter .65s ease-out both;
}

.hs-header::after {
    content: "";
    position: absolute;

    width: 210px;
    height: 210px;

    right: -65px;
    top: -115px;

    border-radius: 50%;
    border: 1px solid rgba(255,255,255,.12);

    box-shadow:
        0 0 0 22px rgba(255,255,255,.025),
        0 0 0 45px rgba(255,255,255,.018);

    pointer-events: none;
}

.hs-brand {
    color: #FFFFFF;
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -.04em;
}

.hs-brand span {
    color: #79DCCB;
}

.hs-tagline {
    color: #D5E9ED;
    font-size: .76rem;
    font-weight: 600;
    letter-spacing: .105em;
    margin-top: .35rem;
}

.hs-status {
    color: #E5F1F3;
    text-align: right;
    font-size: .79rem;
    line-height: 1.8;
}

.hs-status strong {
    color: #A8E8D9;
    font-weight: 800;
}

.hs-status strong::before {
    content: "";
    display: inline-block;

    width: 8px;
    height: 8px;

    border-radius: 50%;
    background: #55D6A1;

    margin-right: 8px;

    box-shadow: 0 0 9px rgba(85,214,161,.45);
}


/* =========================================================
   4. NAVIGATION
========================================================= */

[data-testid="stRadio"] {
    background: rgba(255,255,255,.88);
    border: 1px solid #D1E0E5;
    border-radius: 13px;
    padding: .7rem .85rem;
    box-shadow: 0 6px 18px rgba(18,54,74,.065);
}

[data-testid="stRadio"] label {
    color: var(--hs-navy) !important;
    font-weight: 650 !important;
}

[data-testid="stRadio"] div[role="radiogroup"] {
    gap: .5rem;
    flex-wrap: wrap;
}


/* =========================================================
   5. HERO SECTION
========================================================= */

.hs-hero {
    position: relative;
    overflow: hidden;

    background: var(--hs-white);

    border: 1px solid var(--hs-border);
    border-left: 5px solid var(--hs-teal);

    border-radius: var(--hs-radius);

    padding: 1.7rem;
    margin: .8rem 0 1.35rem;

    box-shadow: var(--hs-shadow);

    animation: hs-fade-up .55s ease-out both;
}

.hs-hero::after {
    content: "";
    position: absolute;

    width: 145px;
    height: 145px;

    right: -65px;
    bottom: -85px;

    border-radius: 50%;
    background: rgba(14,147,132,.055);

    pointer-events: none;
}

.hs-eyebrow {
    color: var(--hs-teal-dark);
    font-size: .73rem;
    font-weight: 800;
    letter-spacing: .13em;
    text-transform: uppercase;
}

.hs-hero h1 {
    color: var(--hs-navy) !important;

    font-size: clamp(1.7rem, 3vw, 2.5rem);
    font-weight: 800;

    margin: .55rem 0;
}

.hs-hero p {
    color: var(--hs-muted);
    max-width: 850px;
    margin-bottom: 0;
    font-size: .96rem;
}


/* =========================================================
   6. SECTION HEADINGS
========================================================= */

.hs-section {
    color: var(--hs-navy);

    font-size: 1.23rem;
    font-weight: 800;

    margin: 1.55rem 0 .85rem;
    padding-left: .75rem;

    border-left: 4px solid var(--hs-teal);
}


/* =========================================================
   7. INFORMATION CARDS
========================================================= */

.hs-card {
    background: var(--hs-white);

    border: 1px solid var(--hs-border);
    border-radius: 13px;

    padding: 1.2rem;

    height: 100%;
    margin-bottom: .7rem;

    box-shadow: var(--hs-shadow);

    transition:
        transform .22s ease,
        box-shadow .22s ease,
        border-color .22s ease;
}

.hs-card:hover {
    transform: translateY(-4px);

    border-color: #A5D8CD;
    box-shadow: var(--hs-shadow-hover);
}

.hs-card-title {
    color: var(--hs-blue);
    font-weight: 800;
    font-size: 1rem;

    margin-bottom: .45rem;
}

.hs-card-text {
    color: var(--hs-muted);
    font-size: .89rem;
    line-height: 1.65;
}


/* =========================================================
   8. METRIC CARDS
========================================================= */

.hs-metric {
    background: var(--hs-white);

    border: 1px solid var(--hs-border);
    border-radius: 13px;

    padding: 1.1rem;

    min-height: 108px;
    height: 100%;

    box-shadow: var(--hs-shadow);

    transition:
        transform .2s ease,
        border-color .2s ease,
        box-shadow .2s ease;
}

.hs-metric:hover {
    transform: translateY(-3px);

    border-color: #9FD5CA;
    box-shadow: var(--hs-shadow-hover);
}

.hs-metric-label {
    color: var(--hs-muted);

    font-size: .73rem;
    font-weight: 800;

    text-transform: uppercase;
    letter-spacing: .055em;
}

.hs-metric-value {
    color: var(--hs-blue);

    font-size: 1.48rem;
    font-weight: 800;

    margin-top: .5rem;
    overflow-wrap: anywhere;
}


/* =========================================================
   9. STREAMLIT METRICS
========================================================= */

[data-testid="stMetric"] {
    background: var(--hs-white);

    border: 1px solid var(--hs-border);
    border-radius: 12px;

    padding: .95rem;

    box-shadow: var(--hs-shadow);

    transition:
        transform .2s ease,
        border-color .2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: #A5D8CD;
}

[data-testid="stMetricLabel"] {
    color: var(--hs-muted) !important;
    font-weight: 650 !important;
}

[data-testid="stMetricValue"] {
    color: var(--hs-blue) !important;

    font-size: clamp(1.15rem, 1.7vw, 1.65rem) !important;
    font-weight: 800 !important;

    line-height: 1.3 !important;
    overflow-wrap: anywhere !important;
}


/* =========================================================
   10. PREDICTION RESULT
========================================================= */

.hs-result {
    background:
        linear-gradient(
            130deg,
            #E6F6F0,
            #F2FAF7
        );

    border: 1px solid #B8DED2;
    border-left: 5px solid var(--hs-teal);

    border-radius: 15px;

    padding: 1.55rem;
    margin: 1.1rem 0;

    text-align: center;

    box-shadow: 0 5px 18px rgba(14,147,132,.075);

    animation: hs-result-enter .45s ease-out both;
}

.hs-result-label {
    color: var(--hs-teal-dark);

    font-size: .75rem;
    font-weight: 800;

    letter-spacing: .09em;
}

.hs-result-value {
    color: var(--hs-navy);

    font-size: clamp(1.4rem, 3vw, 1.85rem);
    font-weight: 850;

    margin-top: .55rem;
    overflow-wrap: anywhere;
}


/* =========================================================
   11. TEXT INPUTS AND PLACEHOLDERS
========================================================= */

.stTextArea label,
.stTextInput label,
.stSelectbox label {
    color: var(--hs-navy) !important;
    font-weight: 750 !important;
}

.stTextArea textarea,
.stTextInput input {
    background: #FFFFFF !important;

    color: var(--hs-text) !important;
    -webkit-text-fill-color: var(--hs-text) !important;

    border: 1px solid #C8D9E1 !important;
    border-radius: 10px !important;

    caret-color: var(--hs-teal) !important;

    transition:
        border-color .2s ease,
        box-shadow .2s ease;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #82939E !important;
    -webkit-text-fill-color: #82939E !important;
    opacity: 1 !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: var(--hs-teal) !important;

    box-shadow:
        0 0 0 3px rgba(14,147,132,.13) !important;
}


/* =========================================================
   12. SELECT BOX
========================================================= */

[data-baseweb="select"] > div {
    border-radius: 9px !important;
    border-color: #C8D9E1 !important;
}

[data-baseweb="select"] > div:focus-within {
    border-color: var(--hs-teal) !important;
    box-shadow: 0 0 0 2px rgba(14,147,132,.12) !important;
}


/* =========================================================
   13. BUTTONS
========================================================= */

.stButton > button,
.stDownloadButton > button {
    min-height: 2.7rem;

    border-radius: 9px;

    font-weight: 750;

    border: 1px solid #B8CDD7;

    background: #FFFFFF;
    color: var(--hs-blue);

    transition:
        transform .2s ease,
        background .2s ease,
        border-color .2s ease,
        box-shadow .2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: var(--hs-mint) !important;

    color: var(--hs-navy) !important;

    border-color: var(--hs-teal) !important;

    transform: translateY(-2px);

    box-shadow: 0 5px 13px rgba(14,147,132,.10);
}

.stButton > button:active,
.stDownloadButton > button:active {
    transform: translateY(0);
}

.stButton > button[kind="primary"] {
    background:
        linear-gradient(
            110deg,
            var(--hs-teal),
            #16A394
        ) !important;

    color: #FFFFFF !important;
    border: none !important;

    box-shadow: 0 4px 12px rgba(14,147,132,.18);
}

.stButton > button[kind="primary"]:hover {
    background: var(--hs-teal-dark) !important;

    box-shadow: 0 7px 16px rgba(14,147,132,.24);
}


/* =========================================================
   14. EXPANDERS
========================================================= */

[data-testid="stExpander"] {
    background: #FFFFFF;

    border: 1px solid var(--hs-border);
    border-radius: 11px;

    box-shadow: 0 3px 10px rgba(18,54,74,.035);

    overflow: hidden;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: var(--hs-navy) !important;
    font-weight: 650 !important;
}

[data-testid="stExpander"] summary:hover {
    color: var(--hs-teal-dark) !important;
}


/* =========================================================
   15. TABLES AND DATAFRAMES
========================================================= */

[data-testid="stDataFrame"] {
    background: #FFFFFF;

    border: 1px solid var(--hs-border);
    border-radius: 11px;

    overflow: hidden;

    box-shadow: var(--hs-shadow);
}

[data-testid="stTable"] {
    border: 1px solid var(--hs-border);
    border-radius: 10px;
    overflow: hidden;
}


/* =========================================================
   16. ALERTS AND NOTICES
========================================================= */

[data-testid="stAlert"] {
    border-radius: 11px;
    border-width: 1px;
    box-shadow: 0 3px 10px rgba(18,54,74,.035);
}


/* =========================================================
   17. PROGRESS AND SPINNER
========================================================= */

.stProgress > div > div > div > div {
    background: var(--hs-teal) !important;
}

[data-testid="stSpinner"] {
    color: var(--hs-teal) !important;
}


/* =========================================================
   18. HEALTHSENSE BRANDED FOOTER
========================================================= */

.hs-footer {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    text-align: center;

    background:
        linear-gradient(125deg, #0C293B 0%, #153F55 58%, #176071 100%);

    color: #E5F2F3;
    border: 1px solid rgba(255,255,255,.09);
    border-top: 4px solid var(--hs-teal);
    border-radius: 16px;

    padding: 1.8rem 1.2rem 1.45rem;
    margin-top: 2rem;

    box-shadow: 0 9px 25px rgba(12,41,59,.15);
    animation: hs-footer-enter .6s ease-out both;
}

.hs-footer::before {
    content: "";
    position: absolute;
    z-index: -1;
    width: 190px;
    height: 190px;
    top: -112px;
    left: -65px;
    border: 1px solid rgba(121,220,203,.17);
    border-radius: 50%;
    box-shadow:
        0 0 0 22px rgba(255,255,255,.025),
        0 0 0 45px rgba(255,255,255,.018);
    pointer-events: none;
}

.hs-footer::after {
    content: "";
    position: absolute;
    z-index: -1;
    width: 150px;
    height: 150px;
    right: -55px;
    bottom: -105px;
    border: 1px solid rgba(121,220,203,.16);
    border-radius: 50%;
    pointer-events: none;
}

.hs-footer-brand {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    color: #FFFFFF;
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -.04em;
}

.hs-footer-icon {
    color: #79DCCB;
    font-size: 1.5rem;
    line-height: 1;
}

.hs-footer-highlight {
    color: #79DCCB;
}

.hs-footer-tagline {
    color: #C9E2E5;
    font-size: .71rem;
    font-weight: 750;
    letter-spacing: .13em;
    line-height: 1.65;
    margin-top: .55rem;
}

.hs-footer-divider {
    width: 58px;
    height: 3px;
    background: linear-gradient(90deg, #0F968B, #79DCCB);
    border-radius: 10px;
    margin: 1.1rem auto;
}

.hs-footer-bottom {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 11px;
    color: #E1EFF0;
    font-size: .79rem;
    font-weight: 650;
}

.hs-footer-dot {
    color: #79DCCB;
    font-size: .6rem;
}

.hs-footer-note {
    color: #AFC8CF;
    font-size: .73rem;
    line-height: 1.6;
    margin-top: .75rem;
}

@keyframes hs-footer-enter {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* =========================================================
   19. DIVIDERS
========================================================= */

hr {
    border-color: var(--hs-border) !important;
    opacity: .9;
}


/* =========================================================
   20. ANIMATIONS
========================================================= */

@keyframes hs-header-enter {
    from {
        opacity: 0;
        transform: translateY(-9px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes hs-fade-up {
    from {
        opacity: 0;
        transform: translateY(13px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes hs-result-enter {
    from {
        opacity: 0;
        transform: translateY(8px) scale(.99);
    }

    to {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}


/* =========================================================
   21. MOBILE RESPONSIVENESS
========================================================= */

@media (max-width: 850px) {

    .hs-brand {
        font-size: 1.65rem;
    }

    .hs-hero {
        padding: 1.25rem;
    }

    .hs-section {
        font-size: 1.12rem;
    }
}

@media (max-width: 700px) {

    .block-container {
        padding-left: .75rem;
        padding-right: .75rem;
    }

    .hs-header {
        flex-direction: column;
        align-items: flex-start;

        padding: 1.1rem;
    }

    .hs-status {
        text-align: left;
    }

    .hs-brand {
        font-size: 1.55rem;
    }

    .hs-tagline {
        font-size: .67rem;
    }

    .hs-hero {
        padding: 1.1rem;
    }

    .hs-result {
        padding: 1.1rem;
    }

    

    [data-testid="stRadio"] div[role="radiogroup"] {
        gap: .25rem;
    }
}


/* =========================================================
   23. EXTRA POLISH - FOCUS, LINKS AND CONTENT SURFACES
========================================================= */

a {
    color: var(--hs-teal-dark);
    text-decoration-thickness: 1px;
    text-underline-offset: 3px;
}

a:hover {
    color: var(--hs-blue);
}

:focus-visible {
    outline: 3px solid rgba(14,147,132,.35) !important;
    outline-offset: 2px !important;
}

[data-testid="stMarkdownContainer"] code {
    color: var(--hs-navy);
    background: #EAF3F4;
    border: 1px solid #D8E7E8;
    border-radius: 5px;
    padding: .12rem .35rem;
}

/* =========================================================
   24. ACCESSIBILITY - REDUCED MOTION
========================================================= */

@media (prefers-reduced-motion: reduce) {

    *,
    *::before,
    *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;

        transition-duration: .01ms !important;
        scroll-behavior: auto !important;
    }

}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------ RESOURCE LOADING -------------------------
@st.cache_resource(show_spinner="Loading HealthSense model and text resources...")
def load_resources():
    """Load trusted local model artifacts and shared NLP preprocessing."""
    missing = [str(path) for path in (MODEL_PATH, VECTORIZER_PATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required model file(s) not found: " + ", ".join(missing))

    # Only load locally generated/trusted pickle files. Never load user uploads.
    trained_model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    # The training notebook and app must use exactly the same preprocessing.
    try:
        from src.preprocessing import preprocess_text as shared_preprocess_text
    except ImportError as exc:
        raise ImportError(
            "Could not import src.preprocessing. Confirm src/preprocessing.py exists "
            "and run Streamlit from the HealthSense project root."
        ) from exc

    evaluation_data = joblib.load(EVALUATION_PATH) if EVALUATION_PATH.is_file() else None

    if not hasattr(trained_model, "predict"):
        raise TypeError("The saved model does not provide a predict() method.")
    if not hasattr(vectorizer, "transform"):
        raise TypeError("The saved TF-IDF vectorizer does not provide transform().")
    if not hasattr(vectorizer, "vocabulary_") or not vectorizer.vocabulary_:
        raise ValueError("The saved TF-IDF vectorizer has no fitted vocabulary.")

    return trained_model, vectorizer, shared_preprocess_text, evaluation_data


try:
    model, tfidf, preprocess_text, evaluation = load_resources()
    # Check that model and vectorizer have compatible feature dimensions.
    feature_count = len(tfidf.vocabulary_)
    model_feature_count = getattr(model, "n_features_in_", feature_count)
    if int(model_feature_count) != int(feature_count):
        raise ValueError(
            f"Model/vectorizer mismatch: model expects {model_feature_count} features, "
            f"but vectorizer creates {feature_count}. Retrain and export both together."
        )
except (FileNotFoundError, LookupError, OSError, ValueError, EOFError,
        ImportError, ModuleNotFoundError, TypeError) as exc:
    st.error("HealthSense could not start because a required resource is missing or incompatible.")
    st.code(str(exc))
    st.info(
        "Check model/healthsense_model.pkl, model/tfidf_vectorizer.pkl, "
        "src/preprocessing.py and the installed Python packages. Restart the app after fixing them."
    )
    st.stop()

# ------------------------------ INPUT VALIDATION -------------------------
SYMPTOM_CUES = {
    "ache", "aching", "allergy", "bleed", "bleeding", "blister", "breath",
    "breathing", "bruise", "burning", "chill", "chills", "cough", "cramp",
    "cramps", "diarrhea", "diarrhoea", "dizzy", "dizziness", "fatigue",
    "fever", "itch", "itching", "joint", "lesion", "nausea", "nauseous",
    "pain", "rash", "redness", "sneeze", "sneezing", "sore", "swelling",
    "throat", "tired", "vomit", "vomiting", "weakness", "wheezing", "headache",
    "migraine", "stomach", "abdominal", "chest", "skin", "runny", "nose",
    "congestion", "infection", "discharge", "stiffness", "pimple", "pimples",
    "appetite", "urination", "urine", "constipation", "indigestion", "ulcer",
    "acne", "dryness", "tingling", "numbness", "swollen", "inflammation",
}
NON_SYMPTOM_QUESTION = re.compile(
    r"^\s*(what is|what are|who is|define|explain|how does|how do|why does|"
    r"tell me about|teach me|meaning of)\b",
    re.IGNORECASE,
)


def validate_symptom_input(original_text: str, cleaned_text: str, vectorizer: Any) -> str | None:
    """Basic scope/length guard. This is not medical or clinical validation."""
    raw = original_text.strip()
    if len(raw) < 4:
        return "Please enter a fuller description (at least a few words)."
    if len(raw.split()) > 250:
        return "Please keep the description within 250 words."
    if NON_SYMPTOM_QUESTION.search(raw):
        return "This project classifies symptom descriptions, not general medical questions."
    if not cleaned_text.strip():
        return "The text became empty after preprocessing. Please add more descriptive words."

    tokens = set(cleaned_text.split())
    has_symptom_cue = bool(tokens.intersection(SYMPTOM_CUES))
    try:
        has_known_vocabulary = vectorizer.transform([cleaned_text]).nnz > 0
    except (ValueError, AttributeError):
        has_known_vocabulary = False

    if not has_symptom_cue and not has_known_vocabulary:
        return "The text does not appear to match the model vocabulary. Try a symptom description used in the project scope."
    return None


# ------------------------------ HELPERS -----------------------------------
def safe_metric(value: Any) -> str:
    try:
        number = float(value)
        if np.isfinite(number):
            return f"{number * 100:.2f}%"
    except (TypeError, ValueError):
        pass
    return "Not available"


def metric_list(evaluation_data: dict, key: str, model_count: int) -> list[float] | None:
    """Normalize list/scalar metrics while validating their dimensions and range."""
    if key not in evaluation_data:
        return None
    value = evaluation_data[key]
    if isinstance(value, (list, tuple, np.ndarray)):
        values = list(value)
    else:
        values = [value] if model_count == 1 else None
    if values is None or len(values) != model_count:
        return None
    try:
        values = [float(item) for item in values]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(item) and 0 <= item <= 1 for item in values):
        return None
    return values


def page_heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="hs-hero"><div class="hs-eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1>{html.escape(title)}</h1><p>{html.escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    st.markdown(f'<div class="hs-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def display_evaluation(data: Any) -> None:
    """Render evaluation outputs defensively; never invent missing metrics."""
    if data is None:
        st.warning("Evaluation file not found. Run the notebook export cell to create model/evaluation_results.pkl.")
        return
    if not isinstance(data, dict):
        st.warning("The evaluation file is not in the expected dictionary format.")
        return

    names = data.get("model_names")
    if not isinstance(names, (list, tuple, np.ndarray)) or not len(names):
        st.warning("Model names are missing from the evaluation file. Re-export evaluation results from the notebook.")
        return
    names = [str(name) for name in names]
    metric_keys = {"Accuracy": "accuracy", "Precision (macro)": "precision",
                   "Recall (macro)": "recall", "F1-score (macro)": "f1_score"}
    columns: dict[str, list] = {"Model": names}
    for label, key in metric_keys.items():
        values = metric_list(data, key, len(names))
        if values is None:
            st.warning(f"The saved '{key}' metric is missing, invalid, or has a different number of entries.")
            return
        columns[label] = values

    results = pd.DataFrame(columns)
    selected_name = str(data.get("selected_model", ""))
    selected_rows = results[results["Model"] == selected_name]
    if not selected_rows.empty:
        st.subheader(f"Selected model: {selected_name}")
        row = selected_rows.iloc[0]
        metric_cols = st.columns(4)
        for col, label in zip(metric_cols, metric_keys.keys()):
            with col:
                st.metric(label, safe_metric(row[label]))
    else:
        st.info("Selected model name is not present in the saved model comparison table.")

    st.subheader("Model comparison")
    chart_data = results.set_index("Model")
    st.bar_chart(chart_data)
    display_table = results.copy()
    for label in metric_keys:
        display_table[label] = (display_table[label] * 100).round(2)
    st.dataframe(display_table, width="stretch", hide_index=True)

    # Optional weighted metrics saved by the training notebook.
    weighted = {}
    for label, key in (("Weighted precision", "weighted_precision"),
                       ("Weighted recall", "weighted_recall"),
                       ("Weighted F1-score", "weighted_f1_score")):
        values = metric_list(data, key, len(names))
        if values is not None:
            weighted[label] = values
    if weighted:
        st.subheader("Weighted evaluation metrics")
        weighted_df = pd.DataFrame({"Model": names, **weighted})
        weighted_display = weighted_df.copy()
        for label in weighted:
            weighted_display[label] = (weighted_display[label] * 100).round(2)
        st.dataframe(weighted_display, width="stretch", hide_index=True)

    st.subheader("Confusion matrix")
    try:
        labels = list(data["class_labels"])
        matrix = np.asarray(data["confusion_matrix"], dtype=int)
        if not labels or matrix.shape != (len(labels), len(labels)):
            raise ValueError("Matrix dimensions do not match the class-label list.")
        if np.any(matrix < 0):
            raise ValueError("Confusion matrix cannot contain negative counts.")
        cm = pd.DataFrame(matrix, index=labels, columns=labels)
        st.caption("Rows represent actual categories; columns represent predicted categories.")
        st.dataframe(cm, width="stretch")
        total = int(matrix.sum())
        correct = int(np.trace(matrix))
        if total:
            st.caption(f"Displayed matrix total: {total:,} test records | Correct classifications on this matrix: {correct:,}")
    except (KeyError, TypeError, ValueError) as exc:
        st.warning("The saved confusion matrix could not be displayed. Re-export the evaluation file.")
        st.caption(str(exc))

    report = data.get("classification_report")
    if report is not None:
        with st.expander("View detailed classification report"):
            try:
                report_df = pd.DataFrame(report).T
                st.dataframe(report_df.round(3), width="stretch")
            except (TypeError, ValueError):
                st.warning("The classification report format is not supported.")

    st.info(
        "These metrics describe the saved notebook evaluation split only. They do not establish "
        "clinical accuracy, safety, or real-world medical reliability. If the test set was used "
        "to choose the best model, the reported score may be optimistic."
    )


# ------------------------------ SESSION STATE ----------------------------
if "symptoms_input" not in st.session_state:
    st.session_state.symptoms_input = ""
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ------------------------------ HEADER / NAV -----------------------------
st.markdown(
    '<div class="hs-header"><div><div class="hs-brand">&#129658; Health<span>Sense</span></div>'
    '<div class="hs-tagline">SMART MEDICAL TEXT CLASSIFICATION USING NLP</div></div>'
    '<div class="hs-status"><strong>ACADEMIC RESEARCH PROTOTYPE</strong><br>Educational use only</div></div>',
    unsafe_allow_html=True,
)

page = st.radio(
    "Main navigation",
    ["Home", "Predict Category", "Model Insights", "Prediction History", "About Project"],
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()

# -------------------------------- HOME ------------------------------------
if page == "Home":
    page_heading(
        "Welcome to HealthSense",
        "Healthcare Text Classification",
        "A B.Tech academic project demonstrating how Natural Language Processing and Machine Learning can classify written symptom descriptions into categories present in a training dataset.",
    )
    section_title("System overview")
    overview = [
        ("MODEL ALGORITHM", type(model).__name__),
        ("TF-IDF FEATURES", f"{len(tfidf.vocabulary_):,}"),
        ("DATASET CATEGORIES", f"{len(getattr(model, 'classes_', [])):,}"),
        ("MODEL ARTIFACT", "Loaded successfully"),
    ]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, overview):
        with col:
            st.markdown(
                f'<div class="hs-metric"><div class="hs-metric-label">{html.escape(label)}</div>'
                f'<div class="hs-metric-value">{html.escape(value)}</div></div>',
                unsafe_allow_html=True,
            )

    section_title("How HealthSense works")
    workflow = [
        ("01 - Text input", "A user enters a short written description."),
        ("02 - Preprocessing", "The shared preprocessing function cleans and normalizes the text."),
        ("03 - TF-IDF", "The fitted vectorizer converts text into numerical features."),
        ("04 - Classification", "The trained classifier returns a dataset category."),
    ]
    cols = st.columns(4)
    for col, (title, description) in zip(cols, workflow):
        with col:
            st.markdown(
                f'<div class="hs-card"><div class="hs-card-title">{html.escape(title)}</div>'
                f'<div class="hs-card-text">{html.escape(description)}</div></div>',
                unsafe_allow_html=True,
            )
    section_title("Important project limitation")
    st.warning(
        "HealthSense is an educational text-classification prototype. A predicted label is only "
        "a match to one of the dataset categories. It is not a diagnosis, does not assess severity, "
        "and must not guide treatment or emergency decisions."
    )

# ------------------------------ PREDICTION -------------------------------
elif page == "Predict Category":
    page_heading(
        "Text classification",
        "Symptom Description",
        "Enter a written description to see which category from the project's training dataset best matches the text.",
    )
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        examples = {
            "Choose a sample": "",
            "Skin-related sample": "I have itching and a skin rash",
            "Headache sample": "I have a headache and feel tired",
            "Cough sample": "I have a cough and a sore throat",
            "Cold sample": "I have sneezing, a runny nose and cough",
        }
        sample_choice = st.selectbox("Sample descriptions", list(examples.keys()))
        if st.button("Use selected sample", width="stretch"):
            st.session_state.symptoms_input = examples[sample_choice]
            st.session_state.prediction_result = None
            st.rerun()

        symptoms = st.text_area(
            "Describe the symptoms",
            key="symptoms_input",
            height=155,
            max_chars=3000,
            placeholder="Example: I have itching and a skin rash",
            help="Enter a short description in plain English. Maximum 250 words.",
        )
        predict_clicked = st.button("Classify text", type="primary",  width="stretch")

    with right:
        st.markdown(
            '<div class="hs-card"><div class="hs-card-title">Processing steps</div>'
            '<div class="hs-card-text">1. Input validation<br>2. Text preprocessing<br>'
            '3. TF-IDF transformation<br>4. Trained model prediction<br>5. Result and model-output review</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="hs-note">Privacy note: this demo keeps prediction history in the current '
            'Streamlit session only. Do not enter names, phone numbers, addresses, or other personal details.</div>',
            unsafe_allow_html=True,
        )

    if predict_clicked:
        st.session_state.prediction_result = None
        if not symptoms.strip():
            st.warning("Please enter a text description before classification.")
        else:
            try:
                with st.spinner("Processing text and running the classifier..."):
                    cleaned = preprocess_text(symptoms)
                    validation_message = validate_symptom_input(symptoms, cleaned, tfidf)
                    if validation_message:
                        st.warning(validation_message)
                    else:
                        features = tfidf.transform([cleaned])
                        if features.nnz == 0:
                            st.warning("No known TF-IDF features were found. Try a more descriptive input.")
                        else:
                            predicted_label = str(model.predict(features)[0])
                            raw_scores = None
                            if hasattr(model, "predict_proba"):
                                raw_scores = np.asarray(model.predict_proba(features)[0], dtype=float)
                                if not np.all(np.isfinite(raw_scores)):
                                    raw_scores = None
                            top_score = float(np.max(raw_scores)) if raw_scores is not None and raw_scores.size else None
                            result = {
                                "original": symptoms.strip(),
                                "cleaned": cleaned,
                                "prediction": predicted_label,
                                "feature_count": int(features.nnz),
                                "scores": raw_scores,
                                "top_score": top_score,
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            }
                            st.session_state.prediction_result = result
                            st.session_state.prediction_history.insert(
                                0,
                                {
                                    "Timestamp": result["timestamp"],
                                    "Input text": result["original"],
                                    "Predicted dataset category": predicted_label,
                                    "Top raw model score (not confidence)": round(top_score, 4) if top_score is not None else "Not available",
                                    "Feature count": result["feature_count"],
                                },
                            )
                            st.session_state.prediction_history = st.session_state.prediction_history[:100]
            except (LookupError, OSError) as exc:
                st.error("A required NLP resource is unavailable. Check the NLTK resources installed for this environment.")
                st.caption(str(exc))
            except (ValueError, TypeError, AttributeError) as exc:
                st.error("The text could not be processed. Check that the model, vectorizer and preprocessing module belong to the same training run.")
                st.caption(str(exc))
            except Exception as exc:
                st.error("An unexpected error occurred during classification. Please review the terminal error details.")
                st.caption(f"{type(exc).__name__}: {exc}")

    result = st.session_state.prediction_result
    if result is not None:
        section_title("Classification result")
        st.markdown(
            '<div class="hs-result"><div class="hs-result-label">BEST-MATCHING DATASET CATEGORY · NOT A DIAGNOSIS</div>'
            f'<div class="hs-result-value">{html.escape(result["prediction"])}</div></div>',
            unsafe_allow_html=True,
        )
        st.info(
            "This is the category selected by the trained model from its known labels. It does not confirm "
            "that a person has that condition. Seek a qualified healthcare professional for medical concerns."
        )
        with st.expander("View text preprocessing and feature details"):
            st.markdown("**Original text**")
            st.write(result["original"])
            st.markdown("**Preprocessed text**")
            st.code(result["cleaned"] or "(empty)", language="text")
            st.write(f"Non-zero TF-IDF features for this input: {result['feature_count']}")

        if result["scores"] is not None:
            st.subheader("Top model outputs")
            scores = result["scores"]
            top_indices = np.argsort(scores)[::-1][: min(3, len(scores))]
            top_df = pd.DataFrame(
                {"Dataset category": np.asarray(model.classes_)[top_indices],
                 "Raw model output": scores[top_indices]}
            )
            st.bar_chart(top_df.set_index("Dataset category"))
            st.dataframe(top_df, width="stretch", hide_index=True)
            st.caption(
                "These are raw classifier outputs (for Multinomial Naive Bayes, class posterior outputs). "
                "They are not calibrated diagnostic confidence, disease probability, or a measure of severity."
            )

    st.caption("Educational use only· Not for diagnosis, treatment, triage, or emergency decisions.")

# ------------------------------ MODEL INSIGHTS ---------------------------
elif page == "Model Insights":
    page_heading(
        "Model information",
        "Model Insights & Evaluation",
        "Technical details of the saved classifier, text vectorizer and evaluation artifacts exported from the training notebook.",
    )
    metric_cols = st.columns(4)
    info = [
        ("Algorithm", type(model).__name__),
        ("TF-IDF vocabulary", f"{len(tfidf.vocabulary_):,}"),
        ("Categories", f"{len(getattr(model, 'classes_', [])):,}"),
        ("Model features", f"{getattr(model, 'n_features_in_', len(tfidf.vocabulary_)):,}"),
    ]
    for col, (label, value) in zip(metric_cols, info):
        with col:
            st.metric(label, value)

    section_title("Classification pipeline")
    st.markdown(
        '<div class="hs-card"><div class="hs-card-title">Raw text -> Input checks -> Shared preprocessing -> TF-IDF -> Trained classifier -> Dataset category</div>'
        '<div class="hs-card-text">The app imports the same preprocessing function used by the project training pipeline. '
        "The saved TF-IDF vectorizer transforms the text; it is not fitted again in the app.</div></div>",
        unsafe_allow_html=True,
    )

    with st.expander("View supported dataset categories"):
        categories = list(getattr(model, "classes_", []))
        st.dataframe(pd.DataFrame({"Category": categories}), width="stretch", hide_index=True)
        st.caption(f"Total model classes: {len(categories)}")

    section_title("Evaluation dashboard")
    display_evaluation(evaluation)

# ------------------------------ HISTORY ----------------------------------
elif page == "Prediction History":
    page_heading(
        "Recent activity",
        "Prediction History",
        "Review and export the classifications generated during this active app session.",
    )
    history = st.session_state.prediction_history
    if not history:
        st.info("No classifications have been made in this session yet.")
    else:
        history_df = pd.DataFrame(history)
        st.metric("Classifications in this session", len(history_df))
        st.dataframe(history_df, width="stretch", hide_index=True)
        csv_bytes = history_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download history as CSV",
            data=csv_bytes,
            file_name="healthsense_prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )
        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.session_state.prediction_result = None
            st.rerun()
    st.caption("History is temporary and session-based. It is not stored in a permanent database.")

# ------------------------------ ABOUT ------------------------------------
elif page == "About Project":
    page_heading(
        "Project documentation",
        "About HealthSense",
        "Smart Medical Text Classification using Natural Language Processing and Machine Learning.",
    )
    st.subheader("Project objective")
    st.write(
        "The objective of HealthSense is to demonstrate a text-classification workflow: "
        "preprocess written symptom descriptions, convert text into TF-IDF features, and use a "
        "trained machine-learning classifier to select a category from the dataset."
    )

    st.subheader("Technologies and their purpose")
    technology_df = pd.DataFrame(
        {
            "Technology": ["Python", "Pandas", "NumPy", "NLTK", "Scikit-learn", "TF-IDF", "Joblib", "Streamlit", "Flask"],
            "Purpose in this project": [
                "Core programming language", "Dataset loading and tabular analysis", "Numerical operations and model-output handling",
                "Stopword handling and lemmatization", "Machine-learning model training and evaluation",
                "Text feature extraction", "Saving and loading trained artifacts", "Interactive project interface",
                "Prediction API component",
            ],
        }
    )
    st.dataframe(technology_df, width="stretch", hide_index=True)

    st.subheader("Project workflow")
    workflow_items = [
        "Load and inspect the symptom text dataset.",
        "Clean empty and duplicate text records.",
        "Preprocess text consistently while preserving negation words.",
        "Split the dataset using stratification.",
        "Fit TF-IDF on training text and transform test text.",
        "Train and compare classification algorithms.",
        "Evaluate the selected model using classification metrics and a confusion matrix.",
        "Save the model, vectorizer and evaluation results.",
        "Load the saved artifacts in the Streamlit application.",
        "Classify new text and display model information.",
    ]
    for index, item in enumerate(workflow_items, start=1):
        st.markdown(f"**{index}.** {item}")

    st.subheader("Responsible-use statement")
    st.warning(
        "This is an academic demonstration trained on a limited labelled dataset. Dataset labels may be "
        "incomplete or imbalanced, and the model has not been clinically validated. Do not use it to "
        "diagnose a condition, recommend medicines, decide treatment, or delay professional care."
    )

# -------------------------------- FOOTER ----------------------------------


# =========================================================
# HEALTHSENSE - FOOTER
# =========================================================

st.markdown(
    """
    <div class="hs-footer">
    <div class="hs-footer-brand"><span class="hs-footer-icon">&#129658;</span><span>Health<span class="hs-footer-highlight">Sense</span></span></div>
    <div class="hs-footer-tagline">SMART MEDICAL TEXT CLASSIFICATION USING NLP</div>
    <div class="hs-footer-divider"></div>
    <div class="hs-footer-bottom"><span>Academic Research Prototype</span><span class="hs-footer-dot">●</span><span>Educational Use Only</span></div>
    <div class="hs-footer-note">A Machine Learning and Natural Language Processing Project</div>
    </div>
    """,
    unsafe_allow_html=True,
)
