import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import numpy as np

# Load dataset
data = pd.read_csv("dataset.csv")

# -------------------------------
# Encode categorical columns
# -------------------------------
le = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = le.fit_transform(data[col])

# -------------------------------
# Features & Target
# -------------------------------
X = data.drop("G3", axis=1)
y = data["G3"]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Model 1: Linear Regression
# -------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# -------------------------------
# Model 2: Random Forest
# -------------------------------
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# -------------------------------
# Evaluation Function
# -------------------------------
def evaluate(model_name, y_test, y_pred):
    print(f"\n🔹 {model_name}")
    print("MAE :", mean_absolute_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("R2  :", r2_score(y_test, y_pred))

evaluate("Linear Regression", y_test, lr_pred)
evaluate("Random Forest", y_test, rf_pred)

# -------------------------------
# Save best model (Random Forest)
# -------------------------------
with open("student_model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("\n✅ Model saved as student_model.pkl")
