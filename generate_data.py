"""
generate_data.py
-----------------
One-time helper script used to CREATE the sample CSV datasets
(data/salary.csv and data/loan.csv) shipped with this project.

You do NOT need to run this file again — the CSVs are already
included in the /data folder. It is kept here only so you can see
exactly how the sample data was generated (full transparency for
your internship report / viva questions).
"""

import numpy as np
import pandas as pd
import os

# Fix random seed so results are reproducible every time
np.random.seed(42)

# Make sure the data folder exists
os.makedirs("data", exist_ok=True)

# ---------------------------------------------------------
# 1. SALARY DATASET (for Linear Regression)
# Columns: YearsExperience, EducationLevel (1=Bachelors,2=Masters,3=PhD),
#          Age, Salary (target, in INR per month)
# ---------------------------------------------------------
n_salary = 150
years_experience = np.round(np.random.uniform(0, 20, n_salary), 1)
education_level = np.random.choice([1, 2, 3], size=n_salary, p=[0.55, 0.35, 0.10])
age = np.round(22 + years_experience + np.random.normal(0, 2, n_salary)).astype(int)

# Salary formula: base + experience weight + education bonus + noise
salary = (
    25000
    + years_experience * 3200
    + education_level * 8000
    + np.random.normal(0, 5000, n_salary)
)
salary = np.round(np.clip(salary, 15000, None), -2)  # round to nearest 100, min 15k

salary_df = pd.DataFrame({
    "YearsExperience": years_experience,
    "EducationLevel": education_level,
    "Age": age,
    "Salary": salary.astype(int)
})
salary_df.to_csv("data/salary.csv", index=False)

# ---------------------------------------------------------
# 2. LOAN DATASET (for Logistic Regression)
# Columns: Income, LoanAmount, CreditScore, Age, Approved (0/1 target)
# ---------------------------------------------------------
n_loan = 200
income = np.round(np.random.uniform(15000, 150000, n_loan), -2)
loan_amount = np.round(np.random.uniform(50000, 2000000, n_loan), -3)
credit_score = np.random.randint(300, 900, n_loan)
age = np.random.randint(21, 60, n_loan)

# Approval logic: higher income & credit score, lower loan burden -> more likely approved
score = (
    (income / 1000) * 0.4
    + (credit_score - 300) * 0.15
    - (loan_amount / income) * 8
    + np.random.normal(0, 15, n_loan)
)
approved = (score > np.median(score)).astype(int)

loan_df = pd.DataFrame({
    "Income": income.astype(int),
    "LoanAmount": loan_amount.astype(int),
    "CreditScore": credit_score,
    "Age": age,
    "Approved": approved
})
loan_df.to_csv("data/loan.csv", index=False)

print("Sample datasets generated: data/salary.csv, data/loan.csv")
