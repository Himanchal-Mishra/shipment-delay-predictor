import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split

def train():
    df = pd.read_csv('../data/processed_data.csv')
    X = df.drop(columns=['Reached.on.Time_Y.N'])
    y = df['Reached.on.Time_Y.N']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=4,
        learning_rate=0.1, random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    joblib.dump(model, '../models/xgb_model.pkl')
    print("Model saved!")

if __name__ == '__main__':
    train()