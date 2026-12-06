# Heart Disease Predictor

A Streamlit application that estimates heart-disease risk from health information using a trained K-Nearest Neighbors (KNN) model.

## Project overview

The app collects patient information such as age, sex, chest-pain type, blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, ST depression, and ST slope. It encodes the inputs to match the model's training features, scales them, and displays a prediction.

The model and preprocessing artifacts are included in this repository:

- `KNN_heart.pkl` — trained KNN classifier
- `scaler.pkl` — fitted feature scaler
- `columns.pkl` — expected model feature order

## Run locally

Python 3.10 or later is recommended.

```bash
python -m pip install streamlit pandas scikit-learn joblib
streamlit run app.py
```

## Disclaimer

This project is for educational purposes only. Its predictions are not a medical diagnosis and should not replace advice from a qualified healthcare professional.
