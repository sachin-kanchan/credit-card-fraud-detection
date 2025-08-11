# Credit Card Fraud Detection

This repository contains the analysis and results for a project focused on detecting fraudulent credit card transactions. The primary goal is to build a high-performing machine learning model that can accurately identify fraud in a highly imbalanced dataset.

The complete analysis and model development process are detailed in a Kaggle notebook.

**Kaggle Notebook:** [Credit Card Fraud Detection Analysis](https://www.kaggle.com/code/sachinkanchan92/credit-card-fraud-detection-analysis)

**Kaggle Dataset:**  [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## 1. Project Overview

### 1.1. Problem Statement

The project aims to construct and optimize a machine learning classifier to distinguish between fraudulent and genuine credit card transactions. We utilize a dataset of 284,807 transactions from European cardholders, which presents two main challenges:

*   **Severe Class Imbalance:** Fraudulent transactions make up only 0.172% of the data, requiring specialized techniques to handle the imbalance.
*   **Anonymized Features:** Most features are PCA-transformed for confidentiality, meaning the model must learn from abstract components.

### 1.2. Evaluation Metric: AUPRC

Given the severe class imbalance, the **Area Under the Precision-Recall Curve (AUPRC)** is used as the primary evaluation metric. AUPRC is more informative than standard accuracy in this context as it focuses on the performance of the minority (fraudulent) class.

---

## 2. Methodology

The project follows a structured machine learning workflow:

1.  **Exploratory Data Analysis (EDA):** Initial analysis to understand the data distribution, feature characteristics, and the extent of the class imbalance.
2.  **Data Preprocessing:**
    *   The `Time` column was dropped as it did not provide significant predictive value.
    *   The `Amount` feature, which was highly skewed, was transformed using a `PowerTransformer`.
    *   The data was split into training (80%) and testing (20%) sets using a stratified split to maintain the class distribution.
3.  **Modeling Strategy:**
    *   **Baseline Models:** Six different classification algorithms were trained on the original, imbalanced data.
    *   **Handling Imbalance:** Three oversampling techniques (Random Oversampling, SMOTE, and ADASYN) were applied to the training data, and the six algorithms were retrained on these balanced datasets.
4.  **Hyperparameter Tuning:** `GridSearchCV` with 5-fold stratified cross-validation was used to find the optimal hyperparameters for each model configuration, optimizing for the AUPRC score.
5.  **Model Evaluation and Selection:** The top-performing models were evaluated on the unseen test set to select the final, most effective model.

---

## 3. Visualizations

### Target Class Imbalance

The following plot illustrates the severe imbalance between non-fraudulent and fraudulent transactions in the dataset.

![Target Imbalance](visualizations/target_imbalance.png)

### Final Model Performance

The final selected model, an XGBoost classifier trained with Random Oversampling, demonstrates excellent performance on the test set.

**Precision-Recall Curve (AUPRC)**

![AUPRC Curve](visualizations/auprc.png)

**ROC Curve (ROC-AUC)**

![ROC-AUC Curve](visualizations/roc-auc.png)

---

## 4. Final Model Selection and Performance

After evaluating 24 different model configurations, a head-to-head comparison of the top three XGBoost models was conducted on the test data.

### At-a-Glance Comparison

| Metric | XGB (Imbalanced) | XGB (ROS) | XGB (SMOTE) |
| :--- | :---: | :---: | :---: |
| **AUPRC (Test Set)** | 0.8795 | **0.8801** | 0.8739 |
| **Fraud Recall** | 0.79 | **0.85** | 0.81 |
| **Fraud Precision** | **0.96** | 0.94 | 0.94 |
| **Fraud F1-Score** | 0.87 | **0.89** | 0.87 |
| **Frauds Detected (out of 98)**| 77 | **83** | 79 |
| **False Alarms (False Positives)**| **~3** | ~5 | ~5 |

### Conclusion on Model Selection

While the XGBoost model trained on the imbalanced data was highly precise, the **XGBoost model with Random Oversampling (XGB-ROS)** was selected as the final model. It achieved the best balance of high recall and precision, successfully identifying the most fraudulent transactions on the unseen test data, which directly aligns with the primary business objective of minimizing financial loss.

### Final Model Performance on Unseen Test Data

The chosen **XGBoost with Random Oversampling (ROS)** model, evaluated on the hold-out test set, yielded the following results:

*   **AUPRC Score:** **0.8801**
*   **ROC AUC Score:** **0.9745**

With an optimal probability threshold of **0.8915**, the model achieved:

*   **Recall (Fraud): 85%** - Successfully identified 83 out of 98 fraudulent transactions.
*   **Precision (Fraud): 94%** - When flagging a transaction as fraud, it was correct 94% of the time.

The most influential features in the final model were the PCA-transformed features `V14`, `V4`, and `V12`.