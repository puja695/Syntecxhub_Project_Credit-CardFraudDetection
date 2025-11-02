# ==========================================================
# Project 2: Credit Card Fraud Detection
# ==========================================================
from src.data_preprocessing import load_data, preprocess_data
from src.model_training import train_random_forest, train_xgboost
from src.model_evaluation import evaluate_model

# --- Step 1: Load Dataset ---
data_path = "data/creditcard.csv"
df = load_data(data_path)

# --- Step 2: Preprocess ---
X_train, X_test, y_train, y_test = preprocess_data(df)

# --- Step 3: Train Models ---
rf_model = train_random_forest(X_train, y_train)
xgb_model = train_xgboost(X_train, y_train)

# --- Step 4: Evaluate Models ---
evaluate_model(rf_model, X_test, y_test, "Random Forest")
evaluate_model(xgb_model, X_test, y_test, "XGBoost")

print("\n🎯 Project Completed Successfully!")
