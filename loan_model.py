"""
loan_model.py
-----------------
Handles everything related to the LOAN APPROVAL PREDICTION model:
  - loading the dataset
  - training a Logistic Regression classifier
  - saving / loading the trained model
  - making predictions (Approved / Rejected) for new user input
"""

import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Path constants (relative to project root)
DATA_PATH = os.path.join("data", "loan.csv")
MODEL_PATH = os.path.join("models", "loan_model.pkl")
SCALER_PATH = os.path.join("models", "loan_scaler.pkl")

FEATURES = ["Income", "LoanAmount", "CreditScore", "Age"]
TARGET = "Approved"


def load_data():
    """Load the loan dataset from CSV into a pandas DataFrame."""
    return pd.read_csv(DATA_PATH)


def train_loan_model():
    """
    Train a Logistic Regression model on the loan dataset,
    save the model + scaler to disk, and return them with metrics.
    """
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    # Split into training and testing sets (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features since Income/LoanAmount are on very different
    # numeric scales than CreditScore/Age -- important for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train the Logistic Regression classifier
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate accuracy on the unseen test set
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    # Save both the model and the scaler (both needed at prediction time)
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return model, {"accuracy": round(accuracy * 100, 2)}


def load_loan_model():
    """
    Load the trained loan model + scaler from disk.
    If they don't exist yet, train them automatically first.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        train_loan_model()
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict_loan(income, loan_amount, credit_score, age):
    """
    Predict loan approval for a single new input.
    Returns a tuple: (result_label, approval_probability)
    """
    model, scaler = load_loan_model()
    input_df = pd.DataFrame(
        [[income, loan_amount, credit_score, age]], columns=FEATURES
    )
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]  # probability of approval

    result_label = "Approved" if prediction == 1 else "Rejected"
    return result_label, round(probability * 100, 2)
