import multiprocessing
import os
import socket
import sys
import threading
import webbrowser
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from werkzeug.serving import make_server


def get_base_path() -> str:
    """Return the base directory for templates and artifacts (works in dev and PyInstaller)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = get_base_path()
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")


class DiabetesPredictorService:
    def __init__(self, artifact_dir: str = ARTIFACTS_DIR):
        self.feature_columns = [
            "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
            "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
            "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
            "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
        ]
        self.scaler = joblib.load(os.path.join(artifact_dir, "scaler.joblib"))
        self.selector = joblib.load(os.path.join(artifact_dir, "selector.joblib"))
        self.model = joblib.load(os.path.join(artifact_dir, "diabetes_model.joblib"))
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1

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


app = Flask(__name__, template_folder=TEMPLATES_DIR)
_predictor = None
_predictor_lock = threading.Lock()


def get_predictor() -> DiabetesPredictorService:
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = DiabetesPredictorService(artifact_dir=ARTIFACTS_DIR)
    return _predictor


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json()
        result = get_predictor().predict_from_dict(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


def find_available_port(preferred_port: int = 5000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferred_port))
            return preferred_port
        except OSError:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]


def main():
    multiprocessing.freeze_support()

    print("=" * 56, flush=True)
    print("  Diabetes Risk Prediction System", flush=True)
    print("=" * 56, flush=True)
    print("Loading model artifacts (this may take ~15-20 seconds)...", flush=True)

    get_predictor()
    print("Model loaded successfully!", flush=True)

    preferred_port = int(os.environ.get("PORT", "5000"))
    port = find_available_port(preferred_port)
    url = f"http://127.0.0.1:{port}"

    server = make_server("127.0.0.1", port, app, threaded=True)
    print(f"Server running at: {url}", flush=True)
    print("Close this window or press Ctrl+C to stop the app.", flush=True)

    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
