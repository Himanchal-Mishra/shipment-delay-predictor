import pandas as pd
import joblib

model = joblib.load('../models/xgb_model.pkl')

def predict(input_dict):
    df = pd.DataFrame([input_dict])
    proba = model.predict_proba(df)[0][1]
    return round(proba, 4)