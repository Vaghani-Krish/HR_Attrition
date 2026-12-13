import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "hr_model.pkl"

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="centered",
)


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


st.title("Employee Attrition Prediction")
st.write("Enter employee details below to predict the likelihood of attrition.")

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"Model file `{MODEL_PATH}` not found. Place your model file in the same "
        "directory as `streamlit_app.py` or update `MODEL_PATH`."
    )
    st.stop()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=80, value=35, step=1)
        monthly_income = st.number_input(
            "Monthly Income ($)", min_value=1000, max_value=50000, value=5000, step=100
        )
        overtime = st.selectbox("OverTime", options=["No", "Yes"])

    with col2:
        business_travel = st.selectbox(
            "Business Travel",
            options=["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
        )
        gender = st.selectbox("Gender", options=["Female", "Male"])
        marital_status = st.selectbox(
            "Marital Status", options=["Single", "Married", "Divorced"]
        )

    submitted = st.form_submit_button("Predict Attrition", use_container_width=True)

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "Age": age,
                "MonthlyIncome": monthly_income,
                "OverTime": overtime,
                "BusinessTravel": business_travel,
                "Gender": gender,
                "MaritalStatus": marital_status,
            }
        ]
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    yes_prob = probabilities[classes.index("Yes")]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.error(f"**Attrition Risk: High ({prediction})** — Probability: **{yes_prob:.1%}**")
    else:
        st.success(f"**Attrition Risk: Low ({prediction})** — Probability of Attrition: **{yes_prob:.1%}**")

    prob_df = pd.DataFrame(
        {"Attrition": classes, "Probability": [f"{p:.2%}" for p in probabilities]}
    )
    st.dataframe(prob_df, hide_index=True, use_container_width=True)
