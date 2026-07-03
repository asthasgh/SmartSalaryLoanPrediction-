"""
salary_model.py
-----------------
Handles everything related to the SALARY PREDICTION model:
  - loading the dataset
  - training a Linear Regression model
  - saving / loading the trained model
  - making predictions for new user input

Kept separate from app.py so the code stays modular and reusable.
"""

import pandas as pd
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# Path constants (relative to project root)
DATA_PATH = os.path.join("data", "salary.csv")
MODEL_PATH = os.path.join("models", "salary_model.pkl")

FEATURES = ["YearsExperience", "EducationLevel", "Age"]
TARGET = "Salary"


def load_data():
    """Load the salary dataset from CSV into a pandas DataFrame."""
    return pd.read_csv(DATA_PATH)


def train_salary_model():
    """
    Train a Linear Regression model on the salary dataset,
    save it to disk, and return the model + evaluation metrics.
    """
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    # Split data into training and testing sets (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train the Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate performance on the unseen test set
    predictions = model.predict(X_test)
    r2 = r2_score(y_test, predictions)          # closer to 1.0 = better fit
    mae = mean_absolute_error(y_test, predictions)  # average error in rupees

    # Make sure the models folder exists, then save the trained model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return model, {"r2_score": round(r2, 3), "mae": round(mae, 2)}


def load_salary_model():
    """
    Load the trained salary model from disk.
    If it doesn't exist yet, train it automatically first.
    """
    if not os.path.exists(MODEL_PATH):
        model, _ = train_salary_model()
        return model
    return joblib.load(MODEL_PATH)


def predict_salary(years_experience, education_level, age):
    """
    Predict salary for a single new input.
    education_level: 1 = Bachelors, 2 = Masters, 3 = PhD
    Returns predicted monthly salary (float).
    """
    model = load_salary_model()
    input_df = pd.DataFrame(
        [[years_experience, education_level, age]], columns=FEATURES
    )
    prediction = model.predict(input_df)[0]
    return max(0, round(prediction, 2))  # salary can't be negative
