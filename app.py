import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "KNN_heart.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")
expected_columns = joblib.load(BASE_DIR / "columns.pkl")

st.title("Heart Disease Prediction App") 
st.markdown("This app predicts the likelihood of heart disease based on user input.")

age = st.slider("Age", 18,100, 50)
sex = st.selectbox("Sex", ['M', 'F'])
chest_pain = st.selectbox("Chest Pain Type", ['ATA', 'NAP', 'TA', 'ASY'])
resting_bp  = st.number_input("Resting Blood Pressure (mm Hg)", 80,200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100,600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
resting_ecg = st.selectbox("Resting ECG Results", ['Normal', 'ST', 'LVH'])
max_hr = st.slider("Maximum Heart Rate Achieved", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", ['Y', 'N'])
oldpeak = st.slider("ST Depression Induced by Exercise Relative to Rest", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
if st.button("Predict"):
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,    
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_M': int(sex == 'M'),
        'ChestPainType_ATA': int(chest_pain == 'ATA'),
        'ChestPainType_NAP': int(chest_pain == 'NAP'),
        'ChestPainType_TA': int(chest_pain == 'TA'),
        'RestingECG_Normal': int(resting_ecg == 'Normal'),
        'RestingECG_ST': int(resting_ecg == 'ST'),
        'ExerciseAngina_Y': int(exercise_angina == 'Y'),
        'ST_Slope_Flat': int(st_slope == 'Flat'),
        'ST_Slope_Up': int(st_slope == 'Up')
    }
    input_df = pd.DataFrame([[raw_input[col] for col in expected_columns]], columns=expected_columns)
    scaler_input = scaler.transform(input_df)
    prediction = model.predict(scaler_input)[0]

    if prediction == 1:
        st.error("⚠️High Risk of Heart Disease")
    else:
        st.success("✅Low Risk of Heart Disease")