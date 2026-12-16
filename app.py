
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

# --------------------------------
# Load Model
# --------------------------------
@st.cache_resource
def load_model():
    bundle = joblib.load("loan_model.pkl")
    return bundle

bundle = load_model()

model = bundle["model"]
preprocessor = bundle["preprocessor"]
feature_names = bundle["feature_names"]
X_train = np.asarray(bundle["X_train"])
feature_names = preprocessor.get_feature_names_out()

# --------------------------------
# Create Explainability Models
# --------------------------------
@st.cache_resource
def create_explainers():
    shap_explainer = shap.LinearExplainer(model, X_train)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=[str(c) for c in model.classes_],
        mode="classification"
    )

    return shap_explainer, lime_explainer

shap_explainer, lime_explainer = create_explainers()

# --------------------------------
# Streamlit UI
# --------------------------------
st.title("Loan Approval Predictor")
st.write("Enter applicant details to check loan eligibility.")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input(
    "Applicant Income", min_value=0, value=5000
)
coapplicant_income = st.number_input(
    "Coapplicant Income", min_value=0, value=0
)
loan_amount = st.number_input(
    "Loan Amount", min_value=0, value=150
)
loan_term = st.selectbox(
    "Loan Term (months)", [360, 180, 120, 240, 300, 480]
)
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

# --------------------------------
# Prediction
# --------------------------------
if st.button("Predict Loan Status"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    # Preprocess input
    processed = preprocessor.transform(input_data)

    if hasattr(processed, "toarray"):
        processed = processed.toarray()

    processed = np.asarray(processed)

    # Predict
    prediction = model.predict(processed)[0]
    probabilities = model.predict_proba(processed)[0]

    approved_index = list(model.classes_).index("Y")
    approval_probability = probabilities[approved_index] * 100

    st.divider()
    st.subheader("Prediction Result")

    if prediction == "Y":
        st.success("Loan Approved!")
    else:
        st.error("Loan Rejected")

    st.metric(
        "Approval Probability",
        f"{approval_probability:.2f}%"
    )
   

   # SHAP Explanation
    st.divider()
    st.subheader("1. SHAP Explanation")

    shap_result = shap_explainer(processed)

    shap_named = shap.Explanation(
        values=shap_result.values[0],
        base_values=shap_result.base_values[0],
        data=processed[0],
        feature_names=list(feature_names)
    )

    shap.plots.waterfall(shap_named, show=False)

    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------
    # LIME Explanation
    # --------------------------------
    st.divider()
    st.subheader("2. LIME Explanation")

    lime_result = lime_explainer.explain_instance(
        data_row=processed[0],
        predict_fn=model.predict_proba,
        num_features=10,
        labels=[approved_index]
    )

    lime_data = lime_result.as_list(label=approved_index)

    lime_df = pd.DataFrame(
        lime_data,
        columns=["Feature", "Contribution"]
    ).sort_values("Contribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = [
        "#16A34A" if value > 0 else "#DC2626"
        for value in lime_df["Contribution"]
    ]

    ax.barh(
        lime_df["Feature"],
        lime_df["Contribution"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LIME Contribution")
    ax.set_title("Local Explanation for Loan Approval")
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Green: supports approval | Red: opposes approval"
    )
