from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

def train_random_forest(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, "random_forest_model.pkl")
    print("✅ Random Forest model saved as random_forest_model.pkl")
    return rf

def train_xgboost(X_train, y_train):
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, "xgboost_model.pkl")
    print("✅ XGBoost model saved as xgboost_model.pkl")
    return xgb
