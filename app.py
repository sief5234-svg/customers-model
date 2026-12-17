import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")
model = joblib.load("model.pkl")

st.title("Customer Churn Prediction")
st.write("Enter customer information to predict the likelihood of churn.")

with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        gender = st.selectbox("Gender", ["Female", "Male"])
        governorate = st.selectbox(
            "Governorate",
            ["Alexandria", "Assut", "Cairo", "Dakahlia", "Gharbia",
             "Giza", "Minya", "Qalyubia", "Sharqia", "Sohag"]
        )
        tenure_months = st.number_input(
            "Tenure (months)", min_value=0, max_value=120, value=12
        )
        contract_type = st.selectbox(
            "Contract Type", ["Month-to-month", "One year", "Two year"]
        )
        plan = st.selectbox("Plan", ["Basic", "Premium", "Standard"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Bank transfer", "Cash", "Credit card", "Mobile wallet"]
        )

    with col2:
        data_usage_gb = st.number_input(
            "Data Usage (GB)", min_value=0.0, value=10.0, step=0.5
        )
        voice_minutes = st.number_input(
            "Voice Minutes", min_value=0, value=200
        )
        sms_count = st.number_input("SMS Count", min_value=0, value=50)
        support_calls = st.number_input("Support Calls", min_value=0, value=1)
        late_payments = st.number_input("Late Payments", min_value=0, value=0)
        monthly_bill_egp = st.number_input(
            "Monthly Bill (EGP)", min_value=0.0, value=200.0, step=10.0
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    customer = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "governorate": governorate,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "plan": plan,
        "payment_method": payment_method,
        "data_usage_gb": data_usage_gb,
        "voice_minutes": voice_minutes,
        "sms_count": sms_count,
        "support_calls": support_calls,
        "late_payments": late_payments,
        "monthly_bill_egp": monthly_bill_egp
    }])

    prediction = int(model.predict(customer)[0])
    probability = float(model.predict_proba(customer)[0][1])

    st.subheader("Prediction")
    if prediction == 1:
        st.error("This customer is likely to leave (Churn).")
    else:
        st.success("This customer is likely to stay.")

    st.write(f"Estimated churn probability: **{probability:.1%}**")
    st.progress(probability)
