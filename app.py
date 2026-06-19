import os
import json
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory
from src.utils import load_artifact, setup_logger

# Initialize logger
logger = setup_logger("app", "reports/pipeline.log")

app = Flask(__name__)

# Load model artifacts once during startup
MODEL_DIR = "models"
try:
    model = load_artifact(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler = load_artifact(os.path.join(MODEL_DIR, "scaler.pkl"))
    engineer = load_artifact(os.path.join(MODEL_DIR, "engineer.pkl"))
    logger.info("Successfully loaded model, scaler, and feature engineer for web app.")
except Exception as e:
    logger.error(f"Error loading model artifacts: {e}. Please ensure train.py has been run.")
    model, scaler, engineer = None, None, None

# Target classes mapping
target_classes = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}

@app.route("/")
def home():
    """Render the dashboard home page with training and evaluation stats."""
    # Load metrics and tuning results to display on the dashboard
    metrics = {"accuracy": 0.0, "weighted_metrics": {"f1_score": 0.0}}
    tuning = {"SVM": {"best_cv_accuracy": 0.0}}
    
    try:
        metrics_path = "reports/evaluation_metrics.json"
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
                
        tuning_path = "reports/hyperparameter_tuning_results.json"
        if os.path.exists(tuning_path):
            with open(tuning_path, "r") as f:
                tuning = json.load(f)
    except Exception as e:
        logger.warning(f"Could not load metrics or tuning reports: {e}")
        
    return render_template("index.html", metrics=metrics, tuning=tuning)

@app.route("/predict", methods=["POST"])
def predict():
    """Predict the Iris species using input dimensions and the loaded model."""
    if not model or not scaler or not engineer:
        return jsonify({"error": "Model not loaded on server. Please run training pipeline first."}), 500
        
    try:
        data = request.get_json()
        sepal_length = float(data.get("sepal_length"))
        sepal_width = float(data.get("sepal_width"))
        petal_length = float(data.get("petal_length"))
        petal_width = float(data.get("petal_width"))
        
        # Structure into a DataFrame
        input_df = pd.DataFrame([{
            "SepalLengthCm": sepal_length,
            "SepalWidthCm": sepal_width,
            "PetalLengthCm": petal_length,
            "PetalWidthCm": petal_width
        }])
        
        # Transform and scale
        engineered_df = engineer.transform(input_df)
        scaled_df = scaler.transform(engineered_df)
        
        # Run prediction
        prediction = int(model.predict(scaled_df)[0])
        probabilities = model.predict_proba(scaled_df)[0].tolist()
        
        response = {
            "predicted_species": target_classes[prediction],
            "probabilities": {target_classes[i]: probabilities[i] for i in range(len(target_classes))}
        }
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error during prediction API call: {e}")
        return jsonify({"error": str(e)}), 400

@app.route("/visuals/<path:filename>")
def static_visuals(filename):
    """Serve visualizations directly from the visuals directory."""
    return send_from_directory("visuals", filename)

if __name__ == "__main__":
    # Host on port 5001 as proposed in the implementation plan
    app.run(host="0.0.0.0", port=5001, debug=True)
