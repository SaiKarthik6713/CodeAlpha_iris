import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from src.data_preprocessing import IrisPreprocessor
from src.feature_engineering import IrisFeatureEngineer
from src.utils import setup_logger, save_artifact

# Initialize logger
logger = setup_logger("train", "reports/pipeline.log")

def train_pipeline(data_path="dataset/Iris.csv", model_dir="models", reports_dir="reports"):
    """Full pipeline for data preprocessing, feature engineering, training, and tuning models."""
    logger.info("--- Starting Iris Classification Training Pipeline ---")
    
    # 1. Initialize preprocessing and feature engineering
    preprocessor = IrisPreprocessor(file_path=data_path)
    engineer = IrisFeatureEngineer(add_ratios=True, add_areas=True)
    
    # Load and preprocess
    X, y = preprocessor.preprocess()
    
    # Run feature engineering
    X_engineered = engineer.transform(X)
    
    # Split and scale
    X_train, X_test, y_train, y_test, scaler = preprocessor.split_and_scale(X_engineered, y)
    
    # 2. Define models and parameter grids
    model_configs = {
        "Logistic_Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                "C": [0.1, 1.0, 10.0, 100.0],
                "solver": ["lbfgs", "liblinear"]
            }
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {
                "n_neighbors": [3, 5, 7, 9],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"]
            }
        },
        "Decision_Tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "params": {
                "max_depth": [3, 5, 7, None],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"]
            }
        },
        "Random_Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 7, None],
                "min_samples_split": [2, 5]
            }
        },
        "SVM": {
            "model": SVC(probability=True, random_state=42),
            "params": {
                "C": [0.1, 1.0, 10.0, 100.0],
                "kernel": ["linear", "rbf", "poly"],
                "gamma": ["scale", "auto"]
            }
        }
    }
    
    best_models = {}
    tuning_results = {}
    
    # 3. Model training & hyperparameter tuning with 5-Fold Cross Validation
    logger.info("Starting model training and tuning via GridSearchCV (5-Fold CV)...")
    for name, config in model_configs.items():
        logger.info(f"Tuning {name}...")
        try:
            grid_search = GridSearchCV(
                estimator=config["model"],
                param_grid=config["params"],
                cv=5,
                scoring="accuracy",
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            best_score = grid_search.best_score_
            best_params = grid_search.best_params_
            
            best_models[name] = {
                "model": best_model,
                "cv_score": best_score,
                "params": best_params
            }
            
            tuning_results[name] = {
                "best_cv_accuracy": float(best_score),
                "best_params": best_params
            }
            logger.info(f"Finished {name}. Best CV Accuracy: {best_score:.4f} with params: {best_params}")
            
        except Exception as e:
            logger.error(f"Error training {name}: {e}")
            
    # 4. Compare models and select best performer
    best_model_name = max(best_models, key=lambda k: best_models[k]["cv_score"])
    best_config = best_models[best_model_name]
    logger.info(f"Model selection complete. Best model is: {best_model_name} with CV Accuracy of {best_config['cv_score']:.4f}")
    
    # 5. Save best model and artifacts
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    save_artifact(best_config["model"], os.path.join(model_dir, "best_model.pkl"))
    save_artifact(scaler, os.path.join(model_dir, "scaler.pkl"))
    save_artifact(engineer, os.path.join(model_dir, "engineer.pkl"))
    logger.info("Saved best model, scaler, and feature engineer to models directory.")
    
    # Save hyperparameter tuning results
    results_path = os.path.join(reports_dir, "hyperparameter_tuning_results.json")
    with open(results_path, "w") as f:
        json.dump(tuning_results, f, indent=4)
    logger.info(f"Tuning results report saved to {results_path}")
    
    print("\n--- Training Pipeline Complete ---")
    print(f"Best Model: {best_model_name}")
    print(f"Best CV Score (Accuracy): {best_config['cv_score']:.4f}")
    print(f"Tuning results saved to: {results_path}\n")

if __name__ == "__main__":
    train_pipeline()
