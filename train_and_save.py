# train_and_save.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
import xgboost as xgb
import joblib # Used for saving our model and encoders

# ------------------ 1️⃣ Global Configuration ------------------
occupations = ['Engineer', 'Doctor', 'Manager', 'Teacher', 'Lawyer', 'Analyst', 'Designer', 'Self-Employed']
genders = ['Male', 'Female']
policy_types = ['Individual', 'Family']
DATASET_FILE = "synthetic_insurance_claims_india.csv"

# ------------------ 2️⃣ Synthetic Dataset Generation ------------------
def create_and_save_dataset(num_records=5000, filename=DATASET_FILE):
    # This function is the same as your original code
    print(f"Generating a new synthetic dataset with {num_records} records...")
    base_data = {
        'Age': np.random.randint(18, 65, size=num_records),
        'Gender': np.random.choice(genders, size=num_records, p=[0.55, 0.45]),
        'BMI': np.random.normal(loc=27.5, scale=4.5, size=num_records).clip(16, 45),
        'Occupation': np.random.choice(occupations, size=num_records),
        'PolicyType': np.random.choice(policy_types, size=num_records),
        'AnnualIncome': np.random.randint(400000, 4000000, size=num_records),
        'HospitalStayDays': np.random.randint(1, 25, size=num_records),
        'Smoker': np.random.choice(['No', 'Yes'], size=num_records, p=[0.8, 0.2]),
        'PreExistingDisease': np.random.choice(['No', 'Yes'], size=num_records, p=[0.85, 0.15]),
        'ChronicDisease': np.random.choice(['No', 'Yes'], size=num_records, p=[0.9, 0.1]),
    }
    df = pd.DataFrame(base_data)
    df['ClaimAmount'] = (df['HospitalStayDays'] * np.random.randint(15000, 25000) +
                         (df['Smoker'] == 'Yes') * 60000)
    df['ClaimRatio'] = df['ClaimAmount'] / df['AnnualIncome']
    df['RiskScore'] = (df['Smoker'] == 'Yes') * 1 + (df['PreExistingDisease'] == 'Yes') * 1 + (df['ChronicDisease'] == 'Yes') * 1

    rejection_score = ((df['ClaimRatio'] ** 1.2) * 20 +
                       df['RiskScore'] * 2.5 +
                       (df['Smoker'] == 'Yes') * 3 +
                       (df['Age'] / 20) +
                       (df['BMI'] - 22) * 0.1 -
                       (df['AnnualIncome'] / 1000000))

    prob_rejection = 1 / (1 + np.exp(-(rejection_score - 10)))
    df['Approved'] = np.where(np.random.rand(num_records) < prob_rejection, 'No', 'Yes')
    df.to_csv(filename, index=False)
    print(f"✅ Dataset saved as '{filename}'")
    return df

# ------------------ Main Execution Block ------------------
if __name__ == '__main__':
    print("Starting training process...")
    
    # 1. Create dataset
    df = create_and_save_dataset(filename=DATASET_FILE)

    # 2. Preprocess data
    df_processed = df.copy()
    categorical_cols = ['Gender', 'Smoker', 'PreExistingDisease', 'ChronicDisease', 'Occupation', 'PolicyType']
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        le_dict[col] = le
    
    target_le = LabelEncoder()
    df_processed['Approved'] = target_le.fit_transform(df_processed['Approved'])

    # 3. Train model
    features = [
        'Age', 'BMI', 'RiskScore', 'ClaimRatio',
        'HospitalStayDays', 'AnnualIncome', 'Smoker', 'PreExistingDisease', 'ChronicDisease'
    ]
    X = df_processed[features]
    y = df_processed['Approved']
    
    data_quantiles = X.quantile([0.25, 0.75]).to_dict()

    clf1 = RandomForestClassifier(n_estimators=100, random_state=42)
    clf2 = GradientBoostingClassifier(n_estimators=100, random_state=42)
    clf3 = xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    ensemble_model = VotingClassifier(estimators=[('rf', clf1), ('gb', clf2), ('xgb', clf3)], voting='soft')
    ensemble_model.fit(X, y)
    print("✅ Model training complete.")

    # 4. Save the necessary objects
    joblib.dump(ensemble_model, 'ensemble_model.joblib')
    joblib.dump(le_dict, 'label_encoders.joblib')
    joblib.dump(target_le, 'target_encoder.joblib')
    joblib.dump(features, 'features.joblib')
    joblib.dump(data_quantiles, 'data_quantiles.joblib')
    
    print("✅ All necessary files saved successfully!")
    print("You can now run the Streamlit app using 'app.py'")