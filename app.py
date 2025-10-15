# app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns

# ------------------ Load Saved Objects ------------------
# Use caching to load model and encoders only once
@st.cache_resource
def load_assets():
    ensemble_model = joblib.load('ensemble_model.joblib')
    le_dict = joblib.load('label_encoders.joblib')
    target_le = joblib.load('target_encoder.joblib')
    features = joblib.load('features.joblib')
    data_quantiles = joblib.load('data_quantiles.joblib')
    
    # Re-create SHAP explainers from the loaded model
    # FIX: Changed model_output to "raw" as required by feature_perturbation="tree_path_dependent"
    explainers = [shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw") for model in ensemble_model.estimators_]
    
    return ensemble_model, le_dict, target_le, features, data_quantiles, explainers

ensemble_model, le_dict, target_le, features, data_quantiles, explainers = load_assets()

# ------------------ Visualization Function (Dashboard) ------------------
def create_decision_dashboard(prediction_label, confidence, explanation_obj, claim_ratio, risk_score):
    is_approved = (prediction_label == 'Yes')
    verdict_color = '#27AE60' if is_approved else '#C0392B'
    verdict_text = 'APPROVED' if is_approved else 'REJECTED'
    
    fig, axes = plt.subplots(4, 1, figsize=(10, 20), gridspec_kw={'height_ratios': [0.5, 1, 0.8, 0.8]})
    fig.patch.set_facecolor('#F8F9F9')
    fig.suptitle('Insurance Claim Decision Dashboard', fontsize=28, weight='bold')

    # --- Panel 1: Main Verdict ---
    ax1 = axes[0]
    ax1.set_facecolor('#FFFFFF')
    for spine in ax1.spines.values(): spine.set_edgecolor('#DDDDDD')
    ax1.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    icon = "" if is_approved else "❌"
    ax1.text(0.5, 0.60, f'{icon} {verdict_text}', ha='center', va='center', fontsize=45, weight='bold', color=verdict_color)
    ax1.text(0.5, 0.25, f'The model predicts this claim will be {verdict_text.lower()}\nwith a {confidence:.1f}% confidence.', ha='center', va='center', fontsize=16, color='#555555', wrap=True)

    # --- Panel 2: Feature Contribution ---
    ax2 = axes[1]
    ax2.set_facecolor('#FFFFFF')
    for spine in ax2.spines.values(): spine.set_edgecolor('#DDDDDD')
    ax2.set_title('Contribution of Your Inputs to the Decision', fontsize=20, weight='bold', pad=20)
    
    shap_df = pd.DataFrame({'feature': explanation_obj.feature_names, 'value': explanation_obj.values, 'data': explanation_obj.data})
    shap_df = shap_df[shap_df['feature'] != 'AnnualIncome'].copy()
    shap_df['positive'] = shap_df['value'] > 0
    shap_df = shap_df.sort_values('value', ascending=False)
    
    def get_context(feature, value):
        q = data_quantiles[feature]
        if value <= q[0.25]: return f"(Low: {value:,.1f})"
        if value >= q[0.75]: return f"(High: {value:,.1f})"
        return f"(Normal: {value:,.1f})"

    def format_label(row):
        feature_name = row['feature']
        value = row['data']
        if feature_name in ['Smoker', 'PreExistingDisease', 'ChronicDisease']:
            return f"{feature_name} = {'Yes' if value==1 else 'No'}"
        if 'Ratio' in feature_name:
            return f"Claim Ratio {get_context(feature_name, value)}"
        return f"{feature_name} {get_context(feature_name, value)}"

    shap_df['label'] = shap_df.apply(format_label, axis=1)
    
    sns.barplot(x='value', y='label', data=shap_df, hue='positive', palette={True: '#27AE60', False: '#C0392B'}, dodge=False, ax=ax2)
    ax2.set_xlabel('← Increases Rejection Risk  |  Increases Approval Chance →', fontsize=12)
    ax2.set_ylabel('')
    ax2.tick_params(axis='y', labelsize=12)
    ax2.legend_.remove()
    ax2.axvline(0, color='black', linewidth=0.8, linestyle='--')

    # --- Panel 3 & 4: Gauges ---
    for i, (ax, title, val, max_val, label_text) in enumerate([
        (axes[2], 'Claim-to-Income Ratio Risk Analysis', claim_ratio, 0.6, f'Your Ratio: {claim_ratio:.2f}'),
        (axes[3], 'Overall Risk Score Analysis', risk_score, 3.0, f'Your Risk Score: {risk_score}')
    ]):
        ax.set_facecolor('#FFFFFF')
        for spine in ax.spines.values(): spine.set_edgecolor('#DDDDDD')
        ax.set_title(title, fontsize=20, weight='bold', pad=20)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.2, 1.2); ax.axis('off')
        colors = ['#2ECC71', '#F1C40F', '#E67E22', '#C0392B']
        labels = ['Low', 'Medium', 'High', 'Very High']
        start_angle = 180
        for j, color in enumerate(colors):
            end_angle = start_angle - 45
            wedge = patches.Wedge(center=(0, 0), r=1, theta1=end_angle, theta2=start_angle, width=0.3, facecolor=color, alpha=0.7)
            ax.add_patch(wedge)
            text_angle = np.deg2rad(start_angle - 22.5)
            ax.text(0.8 * np.cos(text_angle), 0.8 * np.sin(text_angle), labels[j], ha='center', va='center', fontsize=12, weight='bold')
            start_angle = end_angle
        risk_value = min(val / max_val, 1.0)
        angle = 180 - (risk_value * 180)
        ax.arrow(0, 0, 0.9 * np.cos(np.deg2rad(angle)), 0.9 * np.sin(np.deg2rad(angle)), width=0.03, head_width=0.08, head_length=0.1, fc='black', ec='black')
        ax.add_patch(patches.Circle((0, 0), radius=0.1, facecolor='black'))
        ax.text(0, -0.1, label_text, ha='center', va='center', fontsize=16, weight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

# ------------------ Streamlit App UI ------------------
st.set_page_config(page_title="Insurance Claim Predictor", layout="wide")
st.title("🩺 High-Accuracy Insurance Claim Predictor")

st.sidebar.header("Applicant's Details")

# Create input widgets in the sidebar
age = st.sidebar.slider("1. Age", 18, 100, 35)
bmi = st.sidebar.slider("2. Body Mass Index (BMI)", 15.0, 50.0, 27.5)
smoker = st.sidebar.selectbox("3. Is the applicant a smoker?", ("No", "Yes"))
pre_existing_disease = st.sidebar.selectbox("4. Any pre-existing diseases?", ("No", "Yes"))
chronic_disease = st.sidebar.selectbox("5. Any chronic diseases?", ("No", "Yes"))
hospital_stay_days = st.sidebar.slider("6. Expected Hospital Stay (days)", 1, 30, 5)
annual_income = st.sidebar.number_input("7. Annual Income (INR)", min_value=100000, value=800000, step=50000)
claim_amount = st.sidebar.number_input("8. Claim Amount (INR)", min_value=1000, value=150000, step=1000)

if st.sidebar.button("Predict Approval Status"):
    
    # --- 1. Preprocess User Input ---
    sample = {
        'Age': age,
        'BMI': bmi,
        'Smoker': le_dict['Smoker'].transform([smoker])[0],
        'PreExistingDisease': le_dict['PreExistingDisease'].transform([pre_existing_disease])[0],
        'ChronicDisease': le_dict['ChronicDisease'].transform([chronic_disease])[0],
        'HospitalStayDays': hospital_stay_days,
        'AnnualIncome': annual_income,
        'ClaimAmount': claim_amount
    }
    
    input_df = pd.DataFrame([sample])
    input_df['RiskScore'] = input_df['Smoker'] + input_df['PreExistingDisease'] + input_df['ChronicDisease']
    claim_ratio = input_df['ClaimAmount'].iloc[0] / input_df['AnnualIncome'].iloc[0] if input_df['AnnualIncome'].iloc[0] > 0 else 0
    input_df['ClaimRatio'] = claim_ratio
 
    prediction_input_df = input_df[features]

    # --- 2. Make Prediction ---
    pred_index = ensemble_model.predict(prediction_input_df)[0]
    prediction_label = target_le.inverse_transform([pred_index])[0]
    probabilities = ensemble_model.predict_proba(prediction_input_df)[0]
    confidence = max(probabilities) * 100
    
    # --- 3. Explain Prediction using SHAP (ROBUST FIX) ---
    def get_safe_shap_values(explainer, data_instance):
        """
        Gets SHAP values and robustly ensures they are a 1D array.
        This handles inconsistencies between different model explainers.
        """
        try:
            # Pass a NumPy array to avoid potential issues with DataFrame column names/types
            shap_output = explainer.shap_values(data_instance.to_numpy())
            
            # For binary classification, shap_values can return a list of two arrays
            if isinstance(shap_output, list):
                values = shap_output[1] if len(shap_output) > 1 else shap_output[0]
            else:
                values = shap_output

            # Ensure it's a numpy array and flatten to 1D
            values = np.asarray(values)
            if values.ndim > 1:
                values = values.flatten()
            
            # Ensure we have the right number of features
            expected_features = len(data_instance.columns)
            if len(values) != expected_features:
                # If we have too many values, take the first n
                if len(values) > expected_features:
                    values = values[:expected_features]
                else:
                    # If we have too few, pad with zeros
                    padded_values = np.zeros(expected_features)
                    padded_values[:len(values)] = values
                    values = padded_values
            
            return values
            
        except Exception as e:
            st.error(f"Error getting SHAP values: {e}")
            # Return zeros as fallback
            return np.zeros(len(data_instance.columns))

    def get_safe_base_value(explainer):
        """Gets the base value for the positive class."""
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            # For binary classification, we want the positive class (index 1)
            # But if there's only one value, use index 0
            return base_value[1] if len(base_value) > 1 else base_value[0]
        else:
            return base_value

    # Create a list of consistently shaped 1D arrays
    shap_values_list = [get_safe_shap_values(exp, prediction_input_df) for exp in explainers]
    
    # Debug: Check shapes before averaging
    print(f"Number of explainers: {len(shap_values_list)}")
    for i, shap_vals in enumerate(shap_values_list):
        print(f"Explainer {i} SHAP values shape: {shap_vals.shape}")
    
    # Ensure all arrays have the same shape before averaging
    if len(set(vals.shape for vals in shap_values_list)) > 1:
        # If shapes are inconsistent, use the first explainer only
        st.warning("Inconsistent SHAP value shapes detected. Using first model for explanation.")
        avg_shap_values = shap_values_list[0]
    else:
        # Now, safely average the values
        avg_shap_values = np.mean(shap_values_list, axis=0)
    avg_base_value = np.mean([get_safe_base_value(exp) for exp in explainers])

    explanation_obj = shap.Explanation(
        values=avg_shap_values,
        base_values=avg_base_value,
        data=prediction_input_df.iloc[0].values,
        feature_names=features
    )

    # --- 4. Display the Dashboard ---
    st.header("Decision Analysis Dashboard")
    with st.spinner('Generating analysis dashboard...'):
        fig = create_decision_dashboard(prediction_label, confidence, explanation_obj, claim_ratio, input_df['RiskScore'].iloc[0])
        st.pyplot(fig)
else:
    st.info("Please enter the applicant's details in the sidebar and click 'Predict Approval Status' to see the analysis.")

