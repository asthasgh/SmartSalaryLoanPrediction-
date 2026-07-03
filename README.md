# 💼 Smart Salary & Loan Prediction Model

An AI-powered web application built with **Python**, **Streamlit**, and
**Scikit-learn** that predicts:

1. **Monthly Salary** — using **Linear Regression**
2. **Loan Approval Status** — using **Logistic Regression**

Built as an internship project for **SkillOrbit — AI Internship Program**.

---

## 📁 Folder Structure

```
SmartSalaryLoanPrediction/
│
├── app.py                # Main Streamlit UI application
├── salary_model.py        # Salary prediction logic (Linear Regression)
├── loan_model.py           # Loan approval logic (Logistic Regression)
├── train_models.py        # Script to train & save both models
├── generate_data.py       # Script used to create the sample CSVs
├── requirements.txt       # Python dependencies
├── README.md               # Project documentation (this file)
├── .streamlit/
│   └── config.toml         # UI theme configuration
├── models/
│   ├── salary_model.pkl    # Trained Linear Regression model
│   ├── loan_model.pkl      # Trained Logistic Regression model
│   └── loan_scaler.pkl     # Feature scaler for the loan model
├── data/
│   ├── salary.csv          # Sample salary dataset
│   └── loan.csv             # Sample loan dataset
└── assets/                  # (Reserved for images/icons if needed)
```

---

## ⚙️ Features

- ✅ Clean, modular Python code (separate files for UI and ML logic)
- ✅ Automatic model training on first run (no manual step required)
- ✅ Input validation on all form fields
- ✅ Professional sidebar navigation with live model metrics
- ✅ Matplotlib charts for visual insights
- ✅ Model accuracy / R² score displayed in the UI
- ✅ Fully working sample datasets included

---

## 🧠 How the Models Work

### 1. Salary Prediction (Linear Regression)
- **Inputs:** Years of Experience, Education Level, Age
- **Output:** Predicted monthly salary (₹)
- **Algorithm:** `sklearn.linear_model.LinearRegression`
- **Evaluation metric:** R² Score & Mean Absolute Error

### 2. Loan Approval Prediction (Logistic Regression)
- **Inputs:** Income, Loan Amount, Credit Score, Age
- **Output:** Approved / Rejected + probability %
- **Algorithm:** `sklearn.linear_model.LogisticRegression`
- **Evaluation metric:** Accuracy

Both models are trained automatically the first time `app.py` runs, using
`@st.cache_resource` so they are **not** retrained on every click.

---

## ▶️ How to Run Locally / VS Code

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Pre-train models manually:
   ```bash
   python train_models.py
   ```
3. Launch the app:
   ```bash
   streamlit run app.py
   ```
4. Your browser will open automatically at `http://localhost:8501`

---

## ▶️ How to Run on Replit

1. Create a new **Python (Streamlit)** or plain **Python** Repl.
2. Upload/import all project files, keeping the exact folder structure.
3. Open the Replit **Shell** tab and run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py --server.port 8080 --server.address 0.0.0.0
   ```
4. Click **"Open in a new tab"** on the webview that appears.

> Full step-by-step instructions (assuming zero prior experience) are
> provided separately in the internship submission guide.

---

## 🛠️ Common Errors & Fixes

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install -r requirements.txt` |
| `FileNotFoundError: data/salary.csv` | Run the app from the project **root folder**, not from inside a subfolder |
| Blank/white page on Replit | Make sure you used `--server.address 0.0.0.0 --server.port 8080` |
| Models not updating after editing CSV | Delete the `models/` folder and rerun — it will retrain automatically |
| Port already in use | Run `streamlit run app.py --server.port 8502` (any free port) |

---

## 📊 Tech Stack

- Python 3.10+
- Streamlit (UI)
- Scikit-learn (ML models)
- Pandas / NumPy (data handling)
- Matplotlib (visualizations)
- Joblib (model persistence)

---

## 👤 Author

B.Tech CSE, 3rd Year — AI Internship Project @ SkillOrbit
