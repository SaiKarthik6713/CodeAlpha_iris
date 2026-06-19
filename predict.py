import os
import argparse
import pandas as pd
import numpy as np
from src.utils import load_artifact

def predict_species(sepal_length, sepal_width, petal_length, petal_width, model_dir="models"):
    """Predict the species of an Iris flower based on its measurements."""
    # 1. Load artifacts
    model = load_artifact(os.path.join(model_dir, "best_model.pkl"))
    scaler = load_artifact(os.path.join(model_dir, "scaler.pkl"))
    engineer = load_artifact(os.path.join(model_dir, "engineer.pkl"))
    
    # Target mapping definition
    reverse_mapping = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}
    
    # 2. Structure input into a DataFrame matching original columns
    input_data = pd.DataFrame([{
        "SepalLengthCm": sepal_length,
        "SepalWidthCm": sepal_width,
        "PetalLengthCm": petal_length,
        "PetalWidthCm": petal_width
    }])
    
    # 3. Apply feature engineering and scaling
    engineered_data = engineer.transform(input_data)
    scaled_data = scaler.transform(engineered_data)
    
    # 4. Predict
    prediction = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0] if hasattr(model, "predict_proba") else None
    
    predicted_species = reverse_mapping[prediction]
    
    print("\n================ Prediction Results ================")
    print(f"Input Measurements: Sepal ({sepal_length}x{sepal_width} cm), Petal ({petal_length}x{petal_width} cm)")
    print(f"Predicted Class: {predicted_species}")
    
    if probabilities is not None:
        print("\nClass Probabilities:")
        for idx, prob in enumerate(probabilities):
            print(f"  - {reverse_mapping[idx]}: {prob*100:.2f}%")
    print("====================================================")
    
    return predicted_species, probabilities

def main():
    parser = argparse.ArgumentParser(description="Predict Iris Flower Species")
    parser.add_argument("--sepal_length", type=float, help="Sepal Length in cm")
    parser.add_argument("--sepal_width", type=float, help="Sepal Width in cm")
    parser.add_argument("--petal_length", type=float, help="Petal Length in cm")
    parser.add_argument("--petal_width", type=float, help="Petal Width in cm")
    
    args = parser.parse_args()
    
    # If no arguments are provided, enter interactive mode
    if None in [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]:
        print("\n--- Iris Flower Species Predictor (Interactive Mode) ---")
        try:
            sepal_length = float(input("Enter Sepal Length (cm): "))
            sepal_width = float(input("Enter Sepal Width (cm): "))
            petal_length = float(input("Enter Petal Length (cm): "))
            petal_width = float(input("Enter Petal Width (cm): "))
            predict_species(sepal_length, sepal_width, petal_length, petal_width)
        except ValueError:
            print("Error: Please enter numeric values.")
    else:
        predict_species(args.sepal_length, args.sepal_width, args.petal_length, args.petal_width)

if __name__ == "__main__":
    main()
