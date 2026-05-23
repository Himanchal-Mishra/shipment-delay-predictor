import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def evaluate():
    df = pd.read_csv('../data/processed_data.csv')
    X = df.drop(columns=['Reached.on.Time_Y.N'])
    y = df['Reached.on.Time_Y.N']

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model = joblib.load('../models/xgb_model.pkl')
    pred = model.predict(X_test)

    print(f"Accuracy:  {accuracy_score(y_test, pred):.4f}")
    print(f"F1:        {f1_score(y_test, pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, pred):.4f}")

if __name__ == '__main__':
    evaluate()