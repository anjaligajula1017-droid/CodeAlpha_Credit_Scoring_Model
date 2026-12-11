
import gradio as gr
import pandas as pd
import joblib

# Load saved models
scaler = joblib.load("scaler.pkl")
lr_model = joblib.load("credit_scoring_model.pkl")


def predict_creditworthiness(income, debt, payment_history, late_payments):

    if income is None or income <= 0:
        return "Please enter valid income."

    if debt is None or late_payments is None or debt < 0 or late_payments < 0:
        return "Please enter valid values."

    debt_to_income = debt / income

    new_data = pd.DataFrame([{
        "income": income,
        "debt": debt,
        "payment_history": payment_history,
        "late_payments": late_payments,
        "debt_to_income": debt_to_income
    }])

    new_scaled = scaler.transform(new_data)

    prediction = lr_model.predict(new_scaled)[0]
    probability = lr_model.predict_proba(new_scaled)[0][1] * 100

    if prediction == 1:
        result = "Creditworthy"
    else:
        result = "Not Creditworthy"

    return f"Prediction: {result}\nCreditworthiness Probability: {probability:.2f}%"


with gr.Blocks() as app:

    gr.Markdown("# Credit Scoring Prediction System")
    gr.Markdown("Enter applicant details to predict creditworthiness.")

    income = gr.Number(label="Annual Income (₹)", value=50000)
    debt = gr.Number(label="Debt (₹)", value=10000)
    payment_history = gr.Slider(1, 10, value=7, step=1, label="Payment History")
    late_payments = gr.Number(label="Number of Late Payments", value=1)

    predict_btn = gr.Button("Predict Creditworthiness")

    output = gr.Textbox(label="Prediction Result")

    predict_btn.click(
        fn=predict_creditworthiness,
        inputs=[income, debt, payment_history, late_payments],
        outputs=output
    )

app.launch()
