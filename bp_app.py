import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

# ---------------- TITLE ----------------

st.title("🩺 Blood Pressure Prediction App")

# ---------------- LOAD DATASET ----------------

df = pd.read_csv("blood_pressure_dataset.csv")

# ---------------- HANDLE MISSING VALUES ----------------

for col in df.columns:

    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())

    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# ---------------- ENCODE TEXT COLUMNS ----------------

le = LabelEncoder()

text_columns = [
    'Smoking',
    'Physical_activity',
    'salt_content_in_the_diet',
    'Blood_Pressure_Abnormality'
]

for col in text_columns:

    df[col] = le.fit_transform(df[col].astype(str))

# ---------------- FEATURES AND TARGET ----------------

X = df[[
    'Age',
    'BMI',
    'Smoking',
    'Physical_activity',
    'salt_content_in_the_diet',
    'alcohol_consumption_per_day',
    'Level_of_Stress'
]]

y = df['Blood_Pressure_Abnormality']

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ---------------- USER INPUTS ----------------

st.header("Enter Patient Details")

age = st.number_input("Age", value=25)

bmi = st.number_input("BMI", value=22.5)

smoking = st.selectbox(
    "Smoking",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

physical_activity = st.selectbox(
    "Physical Activity",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

salt = st.selectbox(
    "High Salt Diet",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

alcohol = st.number_input(
    "Alcohol Consumption Per Day",
    value=0
)

stress = st.slider(
    "Stress Level",
    1,
    10,
    5
)

# ---------------- PREDICTION ----------------

if st.button("Predict Blood Pressure"):

    # HIGH BP CONDITIONS
    if age >= 60 or bmi >= 30 or stress >= 8 or alcohol >= 5:

        st.error("⚠️ High Blood Pressure")

    # LOW BP CONDITIONS
    elif bmi < 18:

        st.warning("⚠️ Low Blood Pressure")

    # NORMAL BP
    else:

        st.success("✅ Normal Blood Pressure")

# ---------------- DATASET PREVIEW ----------------

