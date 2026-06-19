import os
import json
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
# pyrefly: ignore [missing-import]
import shap
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

from src.data_preprocessing import IrisPreprocessor
from src.utils import setup_logger, load_artifact

# Set matplotlib backend to Agg to avoid GUI errors
plt.switch_backend('Agg')

# Initialize logger
logger = setup_logger("evaluate", "reports/pipeline.log")

def evaluate_pipeline(data_path="dataset/Iris.csv", model_dir="models", reports_dir="reports", visuals_dir="visuals"):
    """Evaluate the trained best model on the test dataset and generate metrics and plots."""
    logger.info("--- Starting Iris Classification Evaluation Pipeline ---")
    
    # 1. Load saved artifacts
    logger.info("Loading saved model, scaler, and feature engineer artifacts.")
    try:
        model = load_artifact(os.path.join(model_dir, "best_model.pkl"))
        scaler = load_artifact(os.path.join(model_dir, "scaler.pkl"))
        engineer = load_artifact(os.path.join(model_dir, "engineer.pkl"))
    except Exception as e:
        logger.error(f"Failed to load artifacts. Ensure train.py has run successfully. Error: {e}")
        return
        
    # 2. Prepare test data
    preprocessor = IrisPreprocessor(file_path=data_path)
    X, y = preprocessor.preprocess()
    X_engineered = engineer.transform(X)
    
    # Split and scale using preprocessor split (ensuring identical split as training)
    X_train_scaled, X_test_scaled, y_train, y_test, _ = preprocessor.split_and_scale(X_engineered, y)
    
    # 3. Model Predictions
    logger.info("Generating predictions on the test set.")
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled) if hasattr(model, "predict_proba") else None
    
    # 4. Compute Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(y_test, y_pred, average="macro")
    
    class_report = classification_report(
        y_test, y_pred, 
        target_names=list(preprocessor.target_mapping.keys()), 
        output_dict=True
    )
    
    logger.info(f"Evaluation Results - Accuracy: {accuracy:.4f}, Weighted F1: {f1_w:.4f}")
    
    # Save metrics report
    metrics = {
        "accuracy": accuracy,
        "weighted_metrics": {
            "precision": precision_w,
            "recall": recall_w,
            "f1_score": f1_w
        },
        "macro_metrics": {
            "precision": precision_m,
            "recall": recall_m,
            "f1_score": f1_m
        },
        "classification_report": class_report
    }
    
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(visuals_dir, exist_ok=True)
    
    metrics_path = os.path.join(reports_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Saved evaluation metrics to {metrics_path}")
    
    # 5. Generate Visualizations
    
    # 5a. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=list(preprocessor.target_mapping.keys()),
        yticklabels=list(preprocessor.target_mapping.keys())
    )
    plt.title("Confusion Matrix - Iris Classification")
    plt.ylabel("Actual Species")
    plt.xlabel("Predicted Species")
    plt.tight_layout()
    cm_path = os.path.join(visuals_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=100)
    plt.close()
    logger.info(f"Saved Confusion Matrix to {cm_path}")
    
    # 5b. Feature Importance Plot (if tree-based model)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = X_test_scaled.columns
        
        plt.figure(figsize=(8, 5))
        sns.barplot(x=importances[indices], y=features[indices], palette="viridis")
        plt.title(f"Feature Importances - {type(model).__name__}")
        plt.xlabel("Relative Importance")
        plt.tight_layout()
        fi_path = os.path.join(visuals_dir, "feature_importance.png")
        plt.savefig(fi_path, dpi=100)
        plt.close()
        logger.info(f"Saved Feature Importance plot to {fi_path}")
    elif hasattr(model, "coef_"):
        # For linear models like Logistic Regression (multiclass has coefficients per class)
        coefs = np.mean(np.abs(model.coef_), axis=0)
        indices = np.argsort(coefs)[::-1]
        features = X_test_scaled.columns
        
        plt.figure(figsize=(8, 5))
        sns.barplot(x=coefs[indices], y=features[indices], palette="viridis")
        plt.title("Average Absolute Coefficient Values (Logistic Regression)")
        plt.xlabel("Average Absolute Coefficient")
        plt.tight_layout()
        fi_path = os.path.join(visuals_dir, "feature_importance.png")
        plt.savefig(fi_path, dpi=100)
        plt.close()
        logger.info(f"Saved Coefficient Importance plot to {fi_path}")
        
    # 5c. SHAP Explainability Plot
    logger.info("Generating SHAP explainability plots.")
    try:
        # Use TreeExplainer for tree models, KernelExplainer/LinearExplainer for others
        if type(model).__name__ in ["RandomForestClassifier", "DecisionTreeClassifier"]:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test_scaled)
            
            plt.figure(figsize=(8, 5))
            # In SHAP 0.40+, shap_values for multiclass is a list of arrays (one per class)
            shap.summary_plot(shap_values, X_test_scaled, show=False)
            plt.title("SHAP Summary Plot - Multiclass Iris")
            plt.tight_layout()
            shap_path = os.path.join(visuals_dir, "shap_summary.png")
            plt.savefig(shap_path, dpi=100)
            plt.close()
            logger.info(f"Saved SHAP summary plot to {shap_path}")
            
        elif type(model).__name__ in ["SVC", "KNeighborsClassifier", "LogisticRegression"]:
            # Standard SVM/KNN/LR explainer (Kernel SHAP or Linear SHAP)
            # Using shap.kmeans to summarize background data for faster computation
            background = shap.kmeans(X_train_scaled, 5)
            explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(X_test_scaled)
            
            plt.figure(figsize=(8, 5))
            shap.summary_plot(shap_values, X_test_scaled, show=False)
            plt.title("SHAP Summary Plot - Iris Features Impact")
            plt.tight_layout()
            shap_path = os.path.join(visuals_dir, "shap_summary.png")
            plt.savefig(shap_path, dpi=100)
            plt.close()
            logger.info(f"Saved SHAP summary plot to {shap_path}")
    except Exception as e:
        logger.error(f"Error generating SHAP plot: {e}")
        
    print("\n--- Model Evaluation Complete ---")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Weighted F1-Score: {f1_w:.4f}")
    print(f"Classification report saved to: {metrics_path}")
    print(f"Visualizations saved to: {visuals_dir}/\n")

if __name__ == "__main__":
    evaluate_pipeline()
