import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Set Page Config
# -------------------------------
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

st.title("🎓 Student Performance Predictor")
st.write("Enter student details below to predict final marks (G3) and pass/fail status.")

# -------------------------------
# Load Models
# -------------------------------
BASE_DIR = r"C:\student_prediction"  # Change if your folder is different

try:
    with open(f"{BASE_DIR}\\student_model_regression.pkl", "rb") as f:
        reg_model = pickle.load(f)

    with open(f"{BASE_DIR}\\student_model_classification.pkl", "rb") as f:
        clf_model = pickle.load(f)

    data = pd.read_csv(f"{BASE_DIR}\\dataset.csv")

except FileNotFoundError:
    st.error("Error: Make sure dataset.csv and model files are in the project folder.")
    st.stop()

# -------------------------------
# Prepare LabelEncoders
# -------------------------------
le_dict = {}
for col in data.select_dtypes(include="object").columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# -------------------------------
# Input Fields
# -------------------------------
st.subheader("Student Details")

col1, col2, col3 = st.columns(3)

with col1:
    school = st.selectbox("School", ["GP", "MS"])
    sex = st.selectbox("Sex", ["F", "M"])
    age = st.number_input("Age", min_value=15, max_value=22, value=16)
    address = st.selectbox("Address", ["U", "R"])
    famsize = st.selectbox("Family Size", ["LE3", "GT3"])
    Pstatus = st.selectbox("Parent Status", ["T", "A"])
    Medu = st.slider("Mother Education (0-4)", 0, 4, 2)
    Fedu = st.slider("Father Education (0-4)", 0, 4, 2)
    Mjob = st.selectbox("Mother Job", ["teacher", "health", "services", "at_home", "other"])
    Fjob = st.selectbox("Father Job", ["teacher", "health", "services", "at_home", "other"])

with col2:
    reason = st.selectbox("Reason for School Choice", ["home", "reputation", "course", "other"])
    guardian = st.selectbox("Guardian", ["mother", "father", "other"])
    traveltime = st.slider("Travel Time (1-4)", 1, 4, 1)
    studytime = st.slider("Study Time (1-4)", 1, 4, 2)
    failures = st.slider("Past Failures (0-3)", 0, 3, 0)
    schoolsup = st.selectbox("School Support", ["yes", "no"])
    famsup = st.selectbox("Family Support", ["yes", "no"])
    paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
    activities = st.selectbox("Extra-curricular Activities", ["yes", "no"])
    nursery = st.selectbox("Attended Nursery", ["yes", "no"])

with col3:
    higher = st.selectbox("Wants Higher Education", ["yes", "no"])
    internet = st.selectbox("Internet Access at Home", ["yes", "no"])
    romantic = st.selectbox("Romantic Relationship", ["yes", "no"])
    famrel = st.slider("Family Relationship (1-5)", 1, 5, 4)
    freetime = st.slider("Free Time (1-5)", 1, 5, 3)
    goout = st.slider("Going Out (1-5)", 1, 5, 3)
    Dalc = st.slider("Workday Alcohol (1-5)", 1, 5, 1)
    Walc = st.slider("Weekend Alcohol (1-5)", 1, 5, 1)
    health = st.slider("Health (1-5)", 1, 5, 3)
    absences = st.number_input("Absences", min_value=0, max_value=75, value=4)
    G1 = st.number_input("G1 (First Period Grade)", min_value=0, max_value=20, value=10)
    G2 = st.number_input("G2 (Second Period Grade)", min_value=0, max_value=20, value=10)

# -------------------------------
# Prepare Input DataFrame
# -------------------------------
input_dict = {
    'school': school, 'sex': sex, 'age': age, 'address': address, 'famsize': famsize,
    'Pstatus': Pstatus, 'Medu': Medu, 'Fedu': Fedu, 'Mjob': Mjob, 'Fjob': Fjob,
    'reason': reason, 'guardian': guardian, 'traveltime': traveltime, 'studytime': studytime,
    'failures': failures, 'schoolsup': schoolsup, 'famsup': famsup, 'paid': paid,
    'activities': activities, 'nursery': nursery, 'higher': higher, 'internet': internet,
    'romantic': romantic, 'famrel': famrel, 'freetime': freetime, 'goout': goout,
    'Dalc': Dalc, 'Walc': Walc, 'health': health, 'absences': absences, 'G1': G1, 'G2': G2
}

input_df = pd.DataFrame([input_dict])

# Encode categorical columns safely
for col in le_dict:
    if col in input_df.columns:
        # Map unseen categories to 0
        input_df[col] = input_df[col].map({k:v for v,k in enumerate(le_dict[col].classes_)}).fillna(0)

# -------------------------------
# Predictions
# -------------------------------
predicted_marks = reg_model.predict(input_df)[0]
predicted_result = clf_model.predict(input_df)[0]

# -------------------------------
# Show Results
# -------------------------------
st.subheader("Prediction Results")
st.success(f"Predicted Final Marks (G3): {predicted_marks:.1f}")
st.info(f"Predicted Result: {'PASS' if predicted_result==1 else 'FAIL'}")
