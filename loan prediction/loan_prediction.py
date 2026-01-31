
# ==========================================
# loan prediction
# Description: Predicts loan using multiple regression models
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

df = pd.read_csv("loan_synthetic.csv")

print("Shape:", df.shape)

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Handle Missing Values
df.fillna(df.median(numeric_only=True), inplace=True)

# visulization
# Target Distribution
plt.figure()
sns.countplot(x='approved', data=df)
plt.title("Loan Approval Distribution")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap='coolwarm') # Fix: Select only numeric dtypes for correlation
plt.title("Feature Correlation Heatmap")
plt.show()

# Histograms
plt.figure()
df['income'].hist()
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Count")
plt.show()

#  Loan Amount Distribution
plt.figure()
df['loan_amount'].hist()
plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Count")
plt.show()

# Boxplot

plt.figure(figsize=(6,4))
sns.boxplot(x=df["loan_amount"])
plt.title("Boxplot of Loan Amount")
plt.show()



# Feature Engineering
df["loan_income_ratio"] = df["loan_amount"] / df["income"]
df["debt_income_ratio"] = df["existing_debt"] / df["income"]



# Define Features & Target
X = df.drop("approved", axis=1)
y = df["approved"]

# One-Hot Encode Categorical Columns
X = pd.get_dummies(X, drop_first=True)


# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42 )



# Standard scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



# Train Models
# Train Models dictionary
models = {}

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:,1]
models["Logistic Regression"] = (lr_pred, lr_prob)

# SVM
svm = SVC(probability=True)
svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)
svm_prob = svm.predict_proba(X_test_scaled)[:,1]
models["SVM"] = (svm_pred, svm_prob)

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:,1]
models["Random Forest"] = (rf_pred, rf_prob)

# XGBoost
xgb = XGBClassifier()
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_prob = xgb.predict_proba(X_test)[:,1]
models["XGBoost"] = (xgb_pred, xgb_prob)

# LightGBM
lgb = LGBMClassifier()
lgb.fit(X_train, y_train)
lgb_pred = lgb.predict(X_test)
lgb_prob = lgb.predict_proba(X_test)[:,1]
models["LightGBM"] = (lgb_pred, lgb_prob)



# model Evaluation


for name, (pred, prob) in models.items():
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("ROC-AUC:", roc_auc_score(y_test, prob))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print("Classification Report:\n", classification_report(y_test, pred))


# Select Best Model

roc_scores = {}

# Re-calculating ROC scores based on current models dictionary structure
for name, (pred, prob) in models.items():
    roc_scores[name] = roc_auc_score(y_test, prob)

for model, score in roc_scores.items():
    print(model, "ROC-AUC:", score)

best_model_name = max(roc_scores, key=roc_scores.get)
print("\nBest Model is:", best_model_name)