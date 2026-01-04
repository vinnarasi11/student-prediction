import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")

# -------------------------------
# Create Pass / Fail column
# -------------------------------
data["Result"] = data["G3"].apply(lambda x: 1 if x >= 10 else 0)

# Drop G3 from features
data = data.drop("G3", axis=1)

# -------------------------------
# Encode categorical columns
# -------------------------------
le = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = le.fit_transform(data[col])

# -------------------------------
# Features & Target
# -------------------------------
X = data.drop("Result", axis=1)
y = data["Result"]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Model 1: Logistic Regression
# -------------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

# -------------------------------
# Model 2: Random Forest Classifier
# -------------------------------
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------
print("\n🔹 Logistic Regression Accuracy:",
      accuracy_score(y_test, log_pred))
print(classification_report(y_test, log_pred))

print("\n🔹 Random Forest Accuracy:",
      accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# -------------------------------
# Save best model (Random Forest)
# -------------------------------
with open("student_pass_fail_model.pkl", "wb") as f:
    pickle.dump(rf_model, f)

print("\n✅ Pass/Fail model saved as student_pass_fail_model.pkl")
