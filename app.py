from pathlib import Path
import logging

import joblib
from flask import Flask, request, jsonify

from src.preprocessing import preprocess_text


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "healthsense_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

MAX_TEXT_LENGTH = 3000
MAX_WORDS = 250
MAX_REQUEST_SIZE = 16 * 1024

app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_SIZE

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("HealthSense.API")


# =========================================================
# LOAD AND VALIDATE MODEL RESOURCES
# =========================================================


def load_resources():

    missing_files = [
        str(path) for path in (MODEL_PATH, VECTORIZER_PATH) if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required model files are missing: " + ", ".join(missing_files)
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    if not callable(getattr(model, "predict", None)):
        raise RuntimeError("Invalid model: predict() method not found.")

    if not callable(getattr(vectorizer, "transform", None)):
        raise RuntimeError("Invalid vectorizer: transform() method not found.")

    # Verify model and vectorizer feature compatibility.
    model_features = getattr(model, "n_features_in_", None)
    vectorizer_features = getattr(vectorizer, "vocabulary_", None)

    if model_features is not None and vectorizer_features is not None:
        if model_features != len(vectorizer_features):
            raise RuntimeError(
                "Model and TF-IDF vectorizer feature counts do not match."
            )

    logger.info("HealthSense model loaded successfully.")
    logger.info("TF-IDF vectorizer loaded successfully.")

    return model, vectorizer


try:
    model, tfidf = load_resources()

except Exception as exc:
    logger.exception("HealthSense resource loading failed.")
    raise RuntimeError(f"HealthSense failed to start: {exc}") from exc


# =========================================================
# STANDARD RESPONSE HELPERS
# =========================================================


def error_response(message, status_code):
    return jsonify({"status": "error", "error": message}), status_code


def success_response(data, status_code=200):
    return jsonify(data), status_code


# =========================================================
# HOME ROUTE
# =========================================================


@app.route("/", methods=["GET"])
def home():

    return success_response(
        {
            "project": "HealthSense",
            "status": "running",
            "version": "1.0.0",
            "message": "Medical text classification API",
            "endpoints": {
                "home": "GET /",
                "health": "GET /health",
                "prediction": "POST /predict",
            },
            "notice": (
                "Educational use only. This API does not provide medical diagnosis."
            ),
        }
    )


# =========================================================
# HEALTH CHECK ROUTE
# =========================================================


@app.route("/health", methods=["GET"])
def health():

    return success_response(
        {
            "status": "ok",
            "model_loaded": model is not None,
            "vectorizer_loaded": tfidf is not None,
            "model_name": type(model).__name__,
            "feature_count": len(tfidf.vocabulary_),
        }
    )


# =========================================================
# PREDICTION ROUTE
# =========================================================


@app.route("/predict", methods=["POST"])
def predict():

    # 1. Validate request content type.
    if not request.is_json:
        return error_response(
            "Send the request using Content-Type: application/json.", 415
        )

    # 2. Parse JSON.
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("Request body must be a valid JSON object.", 400)

    # 3. Validate required field.
    if "symptoms" not in data:
        return error_response("Missing required field: symptoms.", 400)

    symptoms = data["symptoms"]

    if not isinstance(symptoms, str):
        return error_response("'symptoms' must be a text string.", 400)

    symptoms = symptoms.strip()

    # 4. Validate empty input.
    if not symptoms:
        return error_response("Please provide a symptom description.", 400)

    # 5. Validate text length.
    if len(symptoms) > MAX_TEXT_LENGTH:
        return error_response(
            f"Description must not exceed {MAX_TEXT_LENGTH} characters.", 413
        )

    # 6. Validate word count.
    if len(symptoms.split()) > MAX_WORDS:
        return error_response(f"Description must not exceed {MAX_WORDS} words.", 400)

    try:
        # 7. Shared preprocessing.
        cleaned_text = preprocess_text(symptoms)

        if not cleaned_text.strip():
            return error_response("Please enter a more descriptive text.", 400)

        # 8. TF-IDF feature extraction.
        features = tfidf.transform([cleaned_text])

        if features.nnz == 0:
            return success_response(
                {
                    "status": "uncertain",
                    "predicted_category": None,
                    "message": (
                        "No features were recognized by the trained model. "
                        "Please provide a clearer description."
                    ),
                    "notice": ("Educational use only; not a medical diagnosis."),
                }
            )

        # 9. Predict dataset category.
        prediction = model.predict(features)[0]

        response = {
            "status": "success",
            "predicted_category": str(prediction),
            "notice": (
                "This is a dataset classification result, not a medical diagnosis."
            ),
        }

        # 10. Optional raw model score.
        predict_proba = getattr(model, "predict_proba", None)

        if callable(predict_proba):
            probabilities = predict_proba(features)[0]

            if len(probabilities) > 0:
                top_score = float(max(probabilities))

                response["model_score"] = round(top_score, 4)
                response["score_note"] = (
                    "Raw model output; not calibrated medical or diagnostic confidence."
                )

        logger.info("Prediction request processed successfully.")

        return success_response(response)

    except (ValueError, TypeError, AttributeError):
        logger.exception("Invalid prediction input or model operation.")

        return error_response(
            "Prediction could not be completed. "
            "Check model and vectorizer compatibility.",
            400,
        )

    except Exception:
        logger.exception("Unexpected prediction failure.")

        return error_response(
            "An internal error occurred while processing the request.", 500
        )


# =========================================================
# ERROR HANDLERS
# =========================================================


@app.errorhandler(404)
def not_found(error):

    return error_response("Requested API endpoint was not found.", 404)


@app.errorhandler(405)
def method_not_allowed(error):

    return error_response("HTTP method not allowed for this endpoint.", 405)


@app.errorhandler(413)
def request_too_large(error):

    return error_response("Request size exceeds the permitted limit.", 413)


@app.errorhandler(500)
def internal_server_error(error):

    return error_response("An internal server error occurred.", 500)


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":
    logger.info("Starting HealthSense API...")

    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
