"""
train_models.py
-----------------
Standalone script to train BOTH models (salary + loan) and save
them into the /models folder as .pkl files.

Run this manually with:
    python train_models.py

This is also done AUTOMATICALLY the first time app.py is run,
so running this file yourself is optional -- it's useful mainly
if you want to retrain after changing the dataset.
"""

from salary_model import train_salary_model
from loan_model import train_loan_model

if __name__ == "__main__":
    print("Training Salary Prediction model (Linear Regression)...")
    _, salary_metrics = train_salary_model()
    print(f"  -> Done. R2 Score: {salary_metrics['r2_score']}, "
          f"MAE: Rs.{salary_metrics['mae']}")

    print("\nTraining Loan Approval model (Logistic Regression)...")
    _, loan_metrics = train_loan_model()
    print(f"  -> Done. Accuracy: {loan_metrics['accuracy']}%")

    print("\nBoth models trained and saved to the 'models/' folder successfully!")
