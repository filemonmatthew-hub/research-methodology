# Loan Eligibility Prediction Using Machine Learning

A comparative machine learning study and notebook implementation exploring classification algorithms for financial prediction tasks, with an emphasis on Random Forest performance.

## Overview

This project explores the application of machine learning techniques in financial prediction, particularly loan eligibility assessment. It combines a research-based comparison of classification algorithms with practical implementations using Python and Scikit-learn.

The project consists of two main parts:

1. **Research Paper:** A comparative analysis of six machine learning algorithms for loan eligibility prediction, focusing on Random Forest performance, model interpretability, and fairness.
2. **Notebook Implementation:** Practical experiments involving Bank Marketing Prediction and a Random Forest-based Pinjol Eligibility Prediction prototype.

Although both parts explore machine learning in financial contexts, they use different datasets and have different experimental scopes.

## Project Objectives

- Compare the performance of different machine learning classification algorithms.
- Evaluate Random Forest as an alternative for financial eligibility prediction.
- Understand the impact of data preprocessing and feature engineering.
- Analyze model performance using classification evaluation metrics.
- Explore feature importance and explainable AI techniques.
- Implement practical classification experiments using Python.

## Research Paper

**Title:** A Comparative Analysis of Classification Algorithms for Loan Eligibility Prediction: Emphasis on Random Forest Performance

The research compares six supervised machine learning algorithms:

| Algorithm | Description |
|---|---|
| Logistic Regression | Baseline linear classification model |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning using multiple decision trees |
| K-Nearest Neighbors (KNN) | Distance-based classification |
| Support Vector Machine (SVM) | Classification using optimal decision boundaries |
| XGBoost | Gradient boosting-based classification |

### Research Methodology

The research follows several stages:

1. Data collection and exploration.
2. Data preprocessing and handling missing values.
3. Categorical encoding and feature engineering.
4. Class balancing using SMOTE.
5. Training and optimization of classification models.
6. Model evaluation and comparison.
7. Explainable AI analysis using SHAP and LIME.
8. Fairness and bias assessment.

### Research Results

According to the research paper, Random Forest achieved the following results:

| Evaluation | Result |
|---|---:|
| Initial Accuracy | 90.17% |
| Optimized Accuracy | 92.15% |
| Precision (Class 0) | 95% |
| Recall (Class 0) | 89% |
| F1-Score (Class 0) | 92% |
| Precision (Class 1) | 90% |
| Recall (Class 1) | 95% |
| F1-Score (Class 1) | 93% |

The study highlights Random Forest's ability to capture complex relationships in financial data through ensemble learning.

**Note:** These results are reported in the research paper and should not be interpreted as the performance of the uploaded notebook experiments.

## Notebook Implementation

The `Trial_RM.ipynb` notebook contains two practical experiments.

### 1. Bank Marketing Prediction

This experiment compares three classification algorithms:

- Decision Tree
- Random Forest
- Logistic Regression

**Dataset:** Bank Marketing dataset (`bank (1).csv`).

**Target Variable:** `y`

The implementation includes:

- Dataset loading and exploration.
- Missing value handling using mean and most-frequent imputation.
- Categorical encoding using LabelEncoder.
- Train-test splitting (80:20).
- Model training and prediction.
- Accuracy, Precision, Recall, and F1-Score evaluation.
- Confusion matrix visualization.
- Model performance comparison.
- Random Forest feature importance analysis.

### 2. Pinjol Eligibility Prediction

This experiment implements a Random Forest classification model intended as a financial eligibility prediction prototype.

**Model:** Random Forest Classifier

**Dataset:** The current notebook still loads the same Bank Marketing dataset (`bank (1).csv`) used in the first experiment.

The implementation includes:

- Data preprocessing and categorical encoding.
- Feature scaling using StandardScaler.
- Class balancing using SMOTE.
- Random Forest training with 100 estimators and a maximum depth of 10.
- Classification report and accuracy evaluation.
- Eligibility prediction with probability scores.
- Exporting prediction results to CSV.

The prediction output is categorized into:

- Eligible
- Not Eligible

**Important:** The second experiment is still a prototype. Although its intended application is Pinjol Eligibility Prediction, the current implementation does not yet use a dedicated loan or peer-to-peer lending eligibility dataset. Therefore, its predictions should not be treated as validated loan eligibility results.

## Dataset and Experimental Scope

The research paper and notebook implementation have different dataset scopes.

| Component | Dataset | Purpose |
|---|---|---|
| Research Paper | Public loan and credit-related datasets | Comparative loan eligibility analysis |
| Notebook 1 | Bank Marketing dataset | Predicting the target variable `y` |
| Notebook 2 | Same Bank Marketing dataset | Experimental Random Forest eligibility prediction |

The research paper discusses loan-related applicant information, while the notebook uses a bank marketing dataset. Consequently, their results and objectives should be evaluated separately.

## Technologies & Libraries

- **Python** – Main programming language.
- **Google Colab** – Notebook execution environment.
- **Pandas & NumPy** – Data manipulation and numerical computation.
- **Matplotlib & Seaborn** – Data visualization.
- **Scikit-learn** – Machine learning models and evaluation.
- **Imbalanced-learn** – SMOTE implementation.
- **SHAP & LIME** – Explainable AI techniques discussed in the research.

## How to Run

The notebook is designed to run in Google Colab.

1. Clone or download this repository.
2. Open `Trial_RM.ipynb` using Google Colab.
3. Upload the required dataset to Google Drive.
4. Ensure the dataset is located at:

   `MyDrive/Dataset RM/bank (1).csv`

5. Mount Google Drive when prompted.
6. Run the notebook cells sequentially.
7. Review the evaluation metrics, visualizations, and prediction outputs.

### Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

## Limitations & Future Improvements

Several improvements can be made to strengthen the project:

- Use a dedicated loan eligibility dataset for the Pinjol experiment.
- Apply train-test splitting before fitting preprocessing and SMOTE operations to prevent data leakage.
- Implement consistent preprocessing pipelines.
- Expand hyperparameter tuning and cross-validation.
- Integrate SHAP and LIME into the practical notebook.
- Conduct more comprehensive fairness and bias evaluations.
- Validate models using independent test datasets.

## Project Status

**Academic Research & Experimental Implementation**

This repository represents an academic machine learning project combining research analysis and practical experimentation. The notebook implementations are prototypes and may require further refinement, validation, and testing before being used in real-world financial decision-making.

## Authors

**Filemon Matthew Budijanto**  
Computer Science – BINUS University

**Research Collaborators:**
- Felix Christian Tedjawidjaja
- Greito Bintang Fulisesa

---

*This project was developed for academic and educational purposes as part of machine learning research and experimentation.*
