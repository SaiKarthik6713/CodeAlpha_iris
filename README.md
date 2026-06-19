# 🌸 Iris Flower Classification - Machine Learning Pipeline & Web App

[![Internship Task](https://img.shields.io/badge/CodeAlpha-Data%20Science%20Internship-purple.svg)](https://codealpha.tech/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model Accuracy](https://img.shields.io/badge/Accuracy-96.67%25-green.svg)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, internship-ready machine learning classification application that identifies the species of Iris flowers (*Iris-setosa*, *Iris-versicolor*, *Iris-virginica*) based on sepal and petal measurements. Featuring a robust data pipeline, hyperparameter tuning with 5-fold cross-validation, SHAP global explainability, and a premium glassmorphic Flask web interface.

---

## 📂 Project Structure

```
CodeAlpha_Iris_Classification/
├── dataset/
│   └── Iris.csv                     # Raw measurements dataset
├── notebooks/
│   └── eda_and_modeling.ipynb       # Jupyter Notebook for interactive exploration
├── src/
│   ├── data_preprocessing.py        # Loading, splitting, and StandardScaler scaling
│   ├── feature_engineering.py       # Sepal/Petal ratios and area approximations
│   ├── train.py                     # Hyperparameter tuning (GridSearchCV)
│   ├── evaluate.py                  # Test evaluation, metrics, and SHAP explainability
│   └── utils.py                     # Serializer and logger helpers
├── models/
│   ├── best_model.pkl               # Serialized best model (SVM)
│   ├── scaler.pkl                   # Fitted standard scaler
│   └── engineer.pkl                 # Feature engineering transformer
├── reports/
│   ├── evaluation_metrics.json      # Final test set metrics
│   ├── hyperparameter_tuning_results.json # Grid search scores for all models
│   ├── pipeline.log                 # Standard error/info logs
│   ├── project_report.md            # Detailed internship report
│   ├── methodology.md               # Scientific methodology section
│   ├── results_and_discussion.md   # Discussion of results and SHAP plots
│   └── future_scope.md              # Long-term scalability plans
├── visuals/
│   ├── confusion_matrix.png         # Heatmap of predicted vs actual classes
│   ├── feature_importance.png       # Importance of features
│   └── shap_summary.png             # SHAP values summary plot
├── templates/
│   └── index.html                   # HTML frontend dashboard
├── static/
│   ├── css/
│   │   └── style.css                # Premium glassmorphism stylesheet
│   └── js/
│       └── main.js                  # AJax prediction handler and sliders
├── app.py                           # Flask server serving frontend and API
├── train.py                         # Root train script
├── evaluate.py                      # Root evaluation script
├── predict.py                       # CLI interface for instant predictions
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
```

---

## ⚡ Quick Start

### 1. Installation
Clone the repository and install the dependencies inside a virtual environment:
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Run the Pipelines
To clean the dataset, engineer features, perform hyperparameter tuning, and select the best model:
```bash
python train.py
```

To evaluate the best model on test data, generate confusion matrices, feature importances, and SHAP explainability plots:
```bash
python evaluate.py
```

### 3. Run Inference via CLI
You can test the prediction pipeline directly from your terminal:
```bash
# Interactive Mode
python predict.py

# Command Line Arguments Mode
python predict.py --sepal_length 5.1 --sepal_width 3.5 --petal_length 1.4 --petal_width 0.2
```

### 4. Deploy the Flask Web Application
To run the premium web interface locally:
```bash
python app.py
```
Open [http://localhost:5001](http://localhost:5001) in your browser.

---

## 📊 Performance Summary

The GridSearch hyperparameter tuning optimized and compared 5 distinct classification models. The **Support Vector Machine (SVM)** achieved the highest performance:

| Model | Cross-Val Accuracy (5-Fold) | Test Accuracy | Weighted F1-Score |
| :--- | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **97.50%** | **96.67%** | **96.66%** |
| Logistic Regression | 96.67% | 93.33% | 93.33% |
| Decision Tree Classifier | 96.67% | 93.33% | 93.33% |
| K-Nearest Neighbors (KNN) | 95.83% | 96.67% | 96.66% |
| Random Forest Classifier | 95.83% | 93.33% | 93.33% |

---

## 🧬 Feature Engineering Overview
In addition to the raw dimensions (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`), we engineered four additional features that improve structural model performance:
1. **SepalAreaCm2**: SepalLengthCm $\times$ SepalWidthCm (approximates the area of the sepal).
2. **PetalAreaCm2**: PetalLengthCm $\times$ PetalWidthCm (approximates the area of the petal).
3. **SepalRatio**: SepalLengthCm $/$ SepalWidthCm.
4. **PetalRatio**: PetalLengthCm $/$ PetalWidthCm.

SHAP analysis confirms that **Petal Area** and **Petal Width** are the two primary discriminators for class boundary separation.

---

## 🏆 Portfolio Assets
Detailed documentation files are available in the [reports/](reports/) directory:
- [Methodology](reports/methodology.md): Full analysis of data splits, cross validation, and SVM optimization.
- [Results & Discussion](reports/results_and_discussion.md): In-depth analysis of classification bounds, error analysis, and interpretability using SHAP.
- [Project Report](reports/project_report.md): Consolidated technical internship report.
- [Video Script](reports/video_script.txt): A 5-minute presentation script.
- [Resume & LinkedIn Material](reports/resume_points.txt): Ready-to-copy LinkedIn posts and ATS-friendly resume lines.
