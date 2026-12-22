# CrediLens – Explainable Credit Risk Assessment System

CrediLens is a machine learning project that predicts loan default risk using applicant and loan-related information. It combines predictive modelling, probability calibration and SHAP-based explainability to make model behaviour more understandable.

## Objectives

- Perform data cleaning and exploratory data analysis.
- Develop and compare Logistic Regression and XGBoost models.
- Optimise model performance using hyperparameter tuning.
- Apply probability calibration and threshold optimisation.
- Interpret model predictions using SHAP.

## Live Demo

🚀 **Try CrediLens:** [Open Live Application](https://xcrprediction0x1x.streamlit.app/)

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib, Seaborn
- Streamlit
- Joblib

## Dataset

**Credit Risk Dataset** – Kaggle

- Original records: 32,581
- Modelling records after cleaning: 24,629
- Target variable: `loan_status`
  - `0` – Non-default
  - `1` – Default

## Model Performance

XGBoost outperformed Logistic Regression during 5-fold stratified cross-validation.

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| ROC-AUC | 0.876 | 0.948 |
| Accuracy | 0.817 | 0.920 |
| F1-score | 0.663 | 0.821 |

### Final Calibrated XGBoost Model

| Metric | Score |
|---|---:|
| Accuracy | 0.94 |
| Precision | 0.97 |
| Recall | 0.77 |
| F1-score | 0.86 |

Selected classification threshold: **0.697**

## Explainability

SHAP was used to generate:
- Global feature importance through a summary plot.
- A local explanation through a waterfall plot for one test record.

*Note: SHAP explanations cover the underlying XGBoost estimator, not the sigmoid calibration layer.*

## Project Workflow

1. Exploratory Data Analysis
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Model Training and Comparison
5. Hyperparameter Tuning
6. Probability Calibration
7. Threshold Selection
8. Model Evaluation and SHAP Explainability

## Run the Application

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

CrediLens is a standalone academic project developed for educational and research purposes. It is not intended for real-world automated loan approval or rejection.

## Author

**Abhishek Sharma**  
B.Sc. (Hons.) Data Science and Artificial Intelligence  
Indian Institute of Technology Guwahati