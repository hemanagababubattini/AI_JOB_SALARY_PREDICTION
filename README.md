# 💼 AI Job Salary Prediction

An end-to-end Machine Learning project that predicts annual job salaries (USD) based on job-related, company-related, experience, education, and skill information using a Tuned XGBoost Regressor.

## 📌 Project Overview

This project aims to estimate job salaries using historical job market data. It helps understand how factors such as job title, experience level, required skills, company size, industry, and location influence salary.

**Problem Type:** Supervised Machine Learning – Regression

**Target Variable:** `salary_usd`

**Dataset Size:** 15,000 records

**Input Features:** 43 features after feature engineering

## 🎯 Business Objective

- Estimate competitive salaries for different job roles.
- Support recruitment and compensation decisions.
- Understand salary patterns across experience levels and industries.
- Help job seekers understand estimated market salaries.

## 📂 Dataset Information

- Dataset: AI Job Salary Dataset
- Records: 15,000
- Original Columns: 19
- Missing Values: 0
- Duplicate Rows: 0

Dataset source: [Google Drive – AI Job Salary Dataset](https://drive.google.com/file/d/1g-EmWkLb2Fo3QXeyTKYdaHCZKLW3V_hm/view?usp=sharing)

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

## 🔄 Machine Learning Workflow

1. Problem Understanding
2. Data Collection
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Define Features (X) and Target (y)
6. Train-Test Split
7. Data Preprocessing
8. Model Building
9. Model Evaluation
10. Hyperparameter Tuning
11. Best Model Selection
12. Model Saving and Loading
13. Streamlit Deployment

## 🤖 Models Evaluated

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

## 🏆 Final Model Performance

**Selected Model:** Tuned XGBoost Regressor

| Metric | Test Result |
|---|---:|
| MAE | $14,572.58 |
| RMSE | $20,292.71 |
| R² Score | 88.71% |

The final model was selected after comparing multiple regression models and performing hyperparameter tuning.

## 🚀 Run the Application Locally

### 1. Clone the Repository

```bash
git clone https://github.com/hemanagababubattini/AI_JOB_SALARY_PREDICTION.git
```

### 2. Navigate to the Project

```bash
cd AI_JOB_SALARY_PREDICTION
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Streamlit

```bash
streamlit run app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
AI_JOB_SALARY_PREDICTION/
│
├── app.py
├── requirements.txt
├── salary_app_config.json
├── salary_preprocessor.joblib
├── salary_xgboost_model.json
├── README.md
└── .gitignore
```

## 💻 Application Features

- Interactive job information input.
- Company and experience details.
- Education and industry selection.
- Required skills selection.
- AI-powered annual salary prediction.
- Estimated monthly salary display.

## 🔮 Future Improvements

- Deploy the application publicly.
- Add more recent job market data.
- Improve predictions for rare job roles.
- Add salary comparison visualizations.
- Build an API for integration with other applications.

## 👨‍💻 Author

**Project:** AI Job Salary Prediction

**GitHub:** [hemanagababubattini](https://github.com/hemanagababubattini)


## 🚀 Live Demo

The AI Job Salary Prediction application is deployed on Streamlit Community Cloud.

**[Open Live App – AI Job Salary Prediction](https://aijobsalaryprediction-ntjlayugj8gvehukyjtnv5.streamlit.app/)**



---

*Developed as an end-to-end Applied Machine Learning project.*