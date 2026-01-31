🏦 Loan Approval Prediction using Machine Learning

This project predicts whether a loan application will be approved or rejected using multiple Machine Learning classification models.
It is a beginner-friendly end-to-end Data Science project that includes data analysis, preprocessing, model training, and model comparison.

📂 Dataset Overview

The dataset contains financial and personal details of loan applicants, such as:

Income

Loan Amount

Existing Debt

Credit-related information

Other applicant details

🎯 Target Variable: approved

1 = Loan Approved

0 = Loan Not Approved

📊 Exploratory Data Analysis (EDA)

Basic visualizations were created to understand the dataset:

Loan approval distribution (class balance)

Income distribution

Loan amount distribution

Correlation heatmap between features

Boxplot to detect outliers in loan amount

These graphs help understand feature behavior and relationships before model building.

🧹 Data Preprocessing

The following preprocessing steps were applied:

Missing numeric values filled using median

Categorical variables converted using One-Hot Encoding

Feature scaling performed using StandardScaler

🤖 Machine Learning Models Used

Multiple classification models were trained and compared:

Logistic Regression

Random Forest Classifier

Support Vector Machine (SVM)

XGBoost Classifier

This comparison helps understand how different algorithms perform on the same dataset.

📈 Model Evaluation Metrics

All models were evaluated using:

Accuracy

ROC-AUC Score

Confusion Matrix

Classification Report (Precision, Recall, F1-score)

🏆 The model with the highest ROC-AUC score was selected as the best-performing model.

🏆 Final Result

The project automatically selects the best model based on ROC-AUC score and uses it to predict loan approval.

This demonstrates the importance of model comparison instead of relying on just one algorithm.

🛠 Technologies Used

Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

XGBoost

LIGHTGBM