import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify


class DiabetesPredictorService:
    def __init__(self, artifact_dir: str = "artifacts"):
        self.feature_columns = [
            "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
            "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
            "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
            "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
        ]
        self.scaler = joblib.load(os.path.join(artifact_dir, "scaler.joblib"))
        self.selector = joblib.load(os.path.join(artifact_dir, "selector.joblib"))
        self.model = joblib.load(os.path.join(artifact_dir, "diabetes_model.joblib"))

    def predict_from_dict(self, payload: dict) -> dict:
        row = {col: float(payload[col]) for col in self.feature_columns}
        df_input = pd.DataFrame([row], columns=self.feature_columns)

        x_scaled = self.scaler.transform(df_input)
        x_selected = self.selector.transform(x_scaled)

        pred = int(self.model.predict(x_selected)[0])
        prob = float(self.model.predict_proba(x_selected)[0][1]) * 100.0

        return {
            "ok": True,
            "prediction": pred,
            "probability": round(prob, 2)
        }


app = Flask(__name__)
predictor = DiabetesPredictorService(artifact_dir="artifacts")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json()
        result = predictor.predict_from_dict(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)