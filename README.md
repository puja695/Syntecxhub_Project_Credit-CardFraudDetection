## 🕵️‍♀️ Credit Card Fraud Detection using Machine Learning

This project aims to detect fraudulent credit card transactions using advanced machine learning techniques.
It handles **imbalanced data**, applies **SMOTE oversampling**, and compares models like **Random Forest** and **XGBoost** to identify suspicious transactions effectively.

---

### 📊 Dataset

* **Source:** [Kaggle – Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
* **Samples:** 284,807 transactions
* **Features:** 30 (V1–V28 are PCA components, plus `Time`, `Amount`, and `Class`)
* **Target:**

  * `0` → Legitimate
  * `1` → Fraudulent

The dataset is highly **imbalanced**, with only ~0.17% fraudulent cases.

##
The dataset used in this project is available on Kaggle:
[Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)

After downloading, place the `creditcard.csv` file in the `data/` folder:


---

### ⚙️ Project Workflow

1. **Data Loading**
   Load the dataset and check for missing values or anomalies.

2. **Exploratory Data Analysis (EDA)**
   Visualize transaction amounts, time patterns, and class imbalance.

3. **Data Preprocessing**

   * Scaling transaction amounts
   * Splitting into train/test sets
   * Handling imbalance using **SMOTE** (Synthetic Minority Oversampling Technique)

4. **Model Training**

   * Train models like **Random Forest** and **XGBoost**
   * Use grid search or parameter tuning if needed

5. **Model Evaluation**

   * Evaluate using **Confusion Matrix**, **Classification Report**, and **ROC-AUC Curve**
   * Analyze **Precision-Recall Tradeoff**

6. **Model Saving**

   * Save trained models using `joblib` for later use:

     ```python
     import joblib
     joblib.dump(model, 'random_forest_model.pkl')
     ```

---

### 🧠 Algorithms Used

| Model             | Description                 | Purpose                      |
| ----------------- | --------------------------- | ---------------------------- |
| **Random Forest** | Ensemble of decision trees  | Baseline classification      |
| **XGBoost**       | Gradient boosting algorithm | Improved accuracy and recall |

---

### 🧾 Results Summary

| Metric    | Random Forest                         | XGBoost         |
| --------- | ------------------------------------- | --------------- |
| Accuracy  | ~99.9%                                | ~99.9%          |
| Precision | High (few false positives)            | Slightly higher |
| Recall    | Moderate (detects majority of frauds) | Higher recall   |
| ROC-AUC   | >0.95                                 | >0.97           |

*(Actual numbers depend on your run — update this table based on your output.)*

---

### 🧪 How to Run the Project

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/CCFraudDetection.git
   cd CCFraudDetection
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the project**

   ```bash
   python main.py
   ```

4. **View results**

   * Confusion Matrix and Classification Report in terminal
   * ROC and Precision-Recall curves in pop-up plots
   * Trained model saved as `.pkl` file

---

### 🧰 Tech Stack

* **Python 3.8+**
* **Libraries:**

  * pandas
  * numpy
  * scikit-learn
  * xgboost
  * imbalanced-learn (SMOTE)
  * matplotlib / seaborn
  * joblib

---

### 🚀 Future Improvements

* Add **real-time fraud prediction API** using FastAPI or Flask
* Integrate **explainability (SHAP/LIME)** to interpret fraud reasons
* Deploy model as a web app using **Streamlit**
* Automate retraining pipeline with **MLOps (DVC + GitHub Actions)**

---

### 👩‍💻 Author

**Puja Soni**
