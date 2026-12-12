import streamlit as st
import pandas as pd
import joblib

scaler = joblib.load("scaler.pkl")
lr_model = joblib.load("credit_scoring_model.pkl")

st.title("CREDIT SCORING MODEL")
st.write("Predict creditworthiness using Machine Learning")

income = st.number_input("Annual Income (₹)", min_value=1, value=80000)
debt = st.number_input("Existing Debt (₹)", min_value=0, value=10000)
payment_history = st.slider("Payment History", 0, 10, 9)
late_payments = st.number_input("Late Payments", min_value=0, value=1)

if st.button("Predict"):
    debt_to_income = debt / income

    data = pd.DataFrame([[
        income,
        debt,
        payment_history,
        late_payments,
        debt_to_income
    ]], columns=[
        "income",
        "debt",
        "payment_history",
        "late_payments",
        "debt_to_income"
    ])

    scaled_data = scaler.transform(data)
    prediction = lr_model.predict(scaled_data)[0]
    probability = lr_model.predict_proba(scaled_data)[0].max()

    if prediction == 1:
        st.success("CREDITWORTHY")
    else:
        st.error("NOT CREDITWORTHY")

    st.write(f"Prediction Confidence: {probability * 100:.2f}%")


   

