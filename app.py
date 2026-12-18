from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "health_predictor.joblib"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run 'python train.py' first!"
    )

artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
features = artifact["features"]
num_cols = set(artifact["num_cols"])
num_defaults = artifact["num_defaults"]
cat_options = artifact["cat_options"]
target_name = artifact["target_name"]


def make_prediction(raw_values: dict) -> tuple[str, list[tuple[str, float]]]:
    row = {}
    for col in features:
        val = raw_values.get(col, "")
        if col in num_cols:
            row[col] = float(val) if str(val).strip() != "" else float("nan")
        else:
            row[col] = str(val).strip() if str(val).strip() != "" else None

    input_df = pd.DataFrame([row])
    prediction = str(pipeline.predict(input_df)[0])

    probabilities = []
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        probabilities = sorted(
            [(str(cls), round(float(prob) * 100, 1)) for cls, prob in zip(pipeline.classes_, probs)],
            key=lambda item: item[1],
            reverse=True,
        )
    return prediction, probabilities


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probabilities = []
    error = None
    submitted_values = {}

    if request.method == "POST":
        submitted_values = request.form.to_dict()
        try:
            prediction, probabilities = make_prediction(submitted_values)
        except ValueError as exc:
            error = f"Please enter valid numeric values. ({exc})"

    return render_template(
        "index.html",
        features=features,
        num_cols=num_cols,
        num_defaults=num_defaults,
        cat_options=cat_options,
        target_name=target_name,
        prediction=prediction,
        probabilities=probabilities,
        submitted_values=submitted_values,
        error=error,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        prediction, probabilities = make_prediction(data)
        return jsonify(
            {
                "target": target_name,
                "prediction": prediction,
                "probabilities": {cls: pct for cls, pct in probabilities},
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)