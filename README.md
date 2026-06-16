# Project 2: Data Classification Using AI

## Executive Summary
This project creates a strong supervised machine learning pipeline aimed at categorizing medical diagnostic information. Created for the DecodeLabs Industrial Training program, this system showcases expertise in automated data preprocessing, hyperparameter tuning, and model interpretability.

## Architecture & Logic
The system follows a modular, pipeline-based architecture to ensure reproducibility
    1. **Data Loading:** Loads diagnostic datasets, cleaning inputs by eliminating null columns and encoding categorical labels (Malignant/Benign).
    2. **Structural Integrity:** Applies a stratified train-test division to guarantee class balance throughout validation datasets.
    3. **Automated Pipeline:** Uses `Pipeline` to chain imputation and `StandardScaler` (Mean=0, Variance=1) to eliminate feature bias.
    4. **Optimization:** Employs the 'Elbow Method' via `GridSearchCV` logic to determine the optimal number of neighbors (K).
    5. **Interpretability:** Utilizes `permutation_importance` to isolate and visualize the top 10 diagnostic features.



## Key Features
    - **Automated K-Selection:** Empirically identifies the optimal K value to balance accuracy and model complexity.
    - **Diagnostic Rigour:** Evaluates performance beyond accuracy, utilizing ROC/AUC curves and confusion matrices for clinical-grade precision.
    - **Model Explainability:** Provides clear visualizations of feature importance to ensure the model is acting on relevant medical metrics.

## Installation
    1. Clone the repository:
   `    git clone <https://github.com/Mysrerio-us/Task-2-MuhammadAyas.git>`
    2. Install required dependencies:
   `    pip install -r requirements.txt`
    3. Ensure `data.csv` is in the root directory and execute:
   `    python main.py`

