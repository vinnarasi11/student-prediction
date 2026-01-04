import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
import numpy as np
import pickle

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv("dataset.csv")

# -------------------------------
# Regression: Predict G3
# -------------------------------
# Encode categorical columns
le = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = le.fit_transform(data[col])

# Features & Target
X = data.drop("G3", axis=1)
y_reg = data["G3"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Random Forest Regressor
rf_reg = RandomForestRegressor(n_estimators=200, random_state=42)
rf_reg.fit(X_train, y_train)
rf_pred = rf_reg.predict(X_test)

# Evaluation
print("\n=== Regression Metrics ===")
print("Random Forest RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("Random Forest R2  :", r2_score(y_test, rf_pred))

# Save Regression Model
with open("student_model_regression.pkl", "wb") as f:
    pickle.dump(rf_reg, f)

# -------------------------------
# Classification: Pass/Fail
# -------------------------------
data["Result"] = data["G3"].apply(lambda x: 1 if x >= 10 else 0)
y_clf = data["Result"]

# Train/Test split
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

# Random Forest Classifier
rf_clf = RandomForestClassifier(n_estimators=200, random_state=42)
rf_clf.fit(X_train_c, y_train_c)
clf_pred = rf_clf.predict(X_test_c)

# Evaluation
print("\n=== Classification Metrics ===")
print("Random Forest Accuracy:", accuracy_score(y_test_c, clf_pred))

# Save Classification Model
with open("student_model_classification.pkl", "wb") as f:
    pickle.dump(rf_clf, f)

print("\n✅ Models saved successfully!")
