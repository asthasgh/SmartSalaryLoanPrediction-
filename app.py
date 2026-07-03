"""
app.py
-----------------
MAIN STREAMLIT APPLICATION for the Smart Salary & Loan Prediction Model.

This file only handles the UI / user interaction. All the actual
machine learning logic lives in salary_model.py and loan_model.py,
which keeps this file clean and easy to read.

Run with:  streamlit run app.py
"""

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from salary_model import train_salary_model, predict_salary, load_data as load_salary_data
from loan_model import train_loan_model, predict_loan, load_data as load_loan_data

# -----------------------------------------------------------------
# PAGE CONFIG -- must be the first Streamlit command in the script
# -----------------------------------------------------------------
st.set_page_config(
    page_title="Smart Salary & Loan Prediction",
    page_icon="💼",
    layout="wide"
)

# -----------------------------------------------------------------
# CACHED MODEL TRAINING
# Streamlit re-runs this whole script on every interaction, so we
# cache the training step to avoid retraining on every button click.
# -----------------------------------------------------------------
@st.cache_resource
def get_salary_model_and_metrics():
    """Train (or retrieve cached) salary model + its accuracy metrics."""
    model, metrics = train_salary_model()
    return model, metrics


@st.cache_resource
def get_loan_model_and_metrics():
    """Train (or retrieve cached) loan model + its accuracy metrics."""
    model, metrics = train_loan_model()
    return model, metrics


# Train both models automatically on first load
salary_model, salary_metrics = get_salary_model_and_metrics()
loan_model, loan_metrics = get_loan_model_and_metrics()

# -----------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------
with st.sidebar:
    st.title("💼 Smart Prediction Suite")
    st.markdown("### AI Internship Project")
    st.markdown("**SkillOrbit — AI Internship**")
    st.markdown("---")

    page = st.radio(
        "Choose a Module:",
        ["🏠 Home", "💰 Salary Prediction", "🏦 Loan Approval Prediction"]
    )

    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    st.metric("Salary Model R² Score", salary_metrics["r2_score"])
    st.metric("Loan Model Accuracy", f"{loan_metrics['accuracy']}%")

    st.markdown("---")
    st.caption("Built with Python, Streamlit & Scikit-learn")

# -----------------------------------------------------------------
# HOME PAGE
# -----------------------------------------------------------------
if page == "🏠 Home":
    st.title("💼 Smart Salary & Loan Prediction Model")
    st.markdown(
        """
        Welcome to the **Smart Salary & Loan Prediction Model** — an AI-powered
        web application built for the SkillOrbit AI Internship program.

        This project uses two Machine Learning models:
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("💰 Salary Prediction")
        st.write("Uses **Linear Regression** to predict expected monthly "
                  "salary based on experience, education level, and age.")
        st.info(f"Model R² Score: **{salary_metrics['r2_score']}**  \n"
                f"Mean Absolute Error: **±Rs.{salary_metrics['mae']}**")

    with col2:
        st.subheader("🏦 Loan Approval Prediction")
        st.write("Uses **Logistic Regression** to predict whether a loan "
                  "application will be Approved or Rejected.")
        st.info(f"Model Accuracy: **{loan_metrics['accuracy']}%**")

    st.markdown("---")
    st.markdown("Use the sidebar to navigate between modules. 👈")

# -----------------------------------------------------------------
# SALARY PREDICTION PAGE
# -----------------------------------------------------------------
elif page == "💰 Salary Prediction":
    st.title("💰 Salary Prediction")
    st.write("Predict expected monthly salary using **Linear Regression**.")

    st.markdown("#### Enter Candidate Details")
    c1, c2, c3 = st.columns(3)
    with c1:
        years_experience = st.number_input(
            "Years of Experience", min_value=0.0, max_value=40.0,
            value=2.0, step=0.5
        )
    with c2:
        education_level = st.selectbox(
            "Education Level",
            options=[1, 2, 3],
            format_func=lambda x: {1: "Bachelors", 2: "Masters", 3: "PhD"}[x]
        )
    with c3:
        age = st.number_input("Age", min_value=18, max_value=70, value=24)

    predict_btn = st.button("🔮 Predict Salary", type="primary")

    if predict_btn:
        # ---- Input validation ----
        if years_experience < 0 or age < 18:
            st.error("⚠️ Please enter valid values. Age must be 18+ and "
                      "experience cannot be negative.")
        elif years_experience > (age - 18):
            st.error("⚠️ Years of experience seems too high for the given age. "
                      "Please recheck your inputs.")
        else:
            predicted_salary = predict_salary(years_experience, education_level, age)
            st.success(f"### 💵 Predicted Monthly Salary: ₹{predicted_salary:,.2f}")

            # ---- Chart: Experience vs Salary trend from dataset + user point ----
            df = load_salary_data()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(df["YearsExperience"], df["Salary"],
                       alpha=0.5, label="Training Data", color="#4C72B0")
            ax.scatter([years_experience], [predicted_salary],
                       color="red", s=120, marker="*", label="Your Prediction")
            ax.set_xlabel("Years of Experience")
            ax.set_ylabel("Salary (Rs.)")
            ax.set_title("Experience vs Salary")
            ax.legend()
            st.pyplot(fig)

    with st.expander("📁 View Sample Training Data"):
        st.dataframe(load_salary_data().head(20))

# -----------------------------------------------------------------
# LOAN APPROVAL PREDICTION PAGE
# -----------------------------------------------------------------
elif page == "🏦 Loan Approval Prediction":
    st.title("🏦 Loan Approval Prediction")
    st.write("Predict loan approval outcome using **Logistic Regression**.")

    st.markdown("#### Enter Applicant Details")
    c1, c2 = st.columns(2)
    with c1:
        income = st.number_input(
            "Monthly Income (Rs.)", min_value=0, max_value=1000000,
            value=40000, step=1000
        )
        credit_score = st.number_input(
            "Credit Score (300-900)", min_value=300, max_value=900, value=650
        )
    with c2:
        loan_amount = st.number_input(
            "Loan Amount Requested (Rs.)", min_value=1000, max_value=10000000,
            value=200000, step=5000
        )
        age = st.number_input("Applicant Age", min_value=18, max_value=75, value=30)

    predict_btn = st.button("🔮 Predict Loan Approval", type="primary")

    if predict_btn:
        # ---- Input validation ----
        if income <= 0 or loan_amount <= 0:
            st.error("⚠️ Income and Loan Amount must be greater than zero.")
        elif not (300 <= credit_score <= 900):
            st.error("⚠️ Credit score must be between 300 and 900.")
        else:
            result, probability = predict_loan(income, loan_amount, credit_score, age)

            if result == "Approved":
                st.success(f"### ✅ Loan Status: {result}")
            else:
                st.error(f"### ❌ Loan Status: {result}")
            st.write(f"**Approval Probability:** {probability}%")

            # ---- Chart: Approval probability bar chart ----
            fig, ax = plt.subplots(figsize=(5, 3.5))
            bars = ax.bar(
                ["Rejection Chance", "Approval Chance"],
                [100 - probability, probability],
                color=["#C44E52", "#55A868"]
            )
            ax.set_ylabel("Probability (%)")
            ax.set_title("Loan Approval Probability")
            ax.bar_label(bars, fmt="%.1f%%")
            st.pyplot(fig)

    with st.expander("📁 View Sample Training Data"):
        st.dataframe(load_loan_data().head(20))
