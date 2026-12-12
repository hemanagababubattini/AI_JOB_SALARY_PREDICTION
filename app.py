
import streamlit as st
import pandas as pd
import joblib
import json
import os
from xgboost import XGBRegressor

# =====================================================
# 1. FILE PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR, "salary_preprocessor.joblib"
)

XGB_MODEL_PATH = os.path.join(
    BASE_DIR, "salary_xgboost_model.json"
)

CONFIG_PATH = os.path.join(
    BASE_DIR, "salary_app_config.json"
)


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Job Salary Prediction",
    page_icon="💼",
    layout="wide"
)


# =====================================================
# 3. LOAD MODEL AND CONFIGURATION
# =====================================================

@st.cache_resource
def load_preprocessor():
    return joblib.load(PREPROCESSOR_PATH)


@st.cache_resource
def load_xgb_model():
    model = XGBRegressor()
    model.load_model(XGB_MODEL_PATH)
    return model


@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r") as file:
        return json.load(file)


try:
    preprocessor = load_preprocessor()
    xgb_model = load_xgb_model()
    config = load_config()

except Exception as e:
    st.error("Model Loading Failed!")
    st.exception(e)
    st.stop()


# =====================================================
# 4. APPLICATION HEADER
# =====================================================

st.title("💼 AI Job Salary Prediction")

st.write(
    "Predict annual job salaries using "
    "Artificial Intelligence and Machine Learning."
)

st.info(
    "Enter job details below to estimate the "
    "annual salary in USD."
)

st.divider()


# =====================================================
# 5. CONFIGURATION
# =====================================================

default_values = config["default_values"]

categorical_options = config["categorical_options"]

feature_columns = config["columns"]


# =====================================================
# 6. ENCODING MAPPINGS
# =====================================================

experience_mapping = {
    "EN": 0,
    "MI": 1,
    "SE": 2,
    "EX": 3
}

company_size_mapping = {
    "S": 0,
    "M": 1,
    "L": 2
}

education_mapping = {
    "Associate": 0,
    "Bachelor": 1,
    "Master": 2,
    "PhD": 3
}


# =====================================================
# 7. JOB INFORMATION INPUT
# =====================================================

st.header("1. Job Information")

col1, col2 = st.columns(2)

with col1:

    job_title = st.selectbox(
        "Job Title",
        categorical_options["job_title"]
    )

    experience_level = st.selectbox(
        "Experience Level",
        ["EN", "MI", "SE", "EX"],
        format_func=lambda x: {
            "EN": "Entry Level",
            "MI": "Mid Level",
            "SE": "Senior Level",
            "EX": "Executive"
        }[x]
    )

    years_experience = st.number_input(
        "Years of Experience",
        min_value=0,
        max_value=19,
        value=int(default_values["years_experience"])
    )

    employment_type = st.selectbox(
        "Employment Type",
        categorical_options["employment_type"]
    )


with col2:

    education_required = st.selectbox(
        "Education Required",
        ["Associate", "Bachelor", "Master", "PhD"]
    )

    industry = st.selectbox(
        "Industry",
        categorical_options["industry"]
    )

    salary_currency = st.selectbox(
        "Salary Currency",
        categorical_options["salary_currency"]
    )

    remote_ratio = st.selectbox(
        "Remote Work Ratio",
        [0, 50, 100],
        index=1
    )


# =====================================================
# 8. COMPANY INFORMATION
# =====================================================

st.header("2. Company Information")

col3, col4 = st.columns(2)

with col3:

    company_name = st.selectbox(
        "Company Name",
        categorical_options["company_name"]
    )

    company_location = st.selectbox(
        "Company Location",
        categorical_options["company_location"]
    )


with col4:

    company_size = st.selectbox(
        "Company Size",
        ["S", "M", "L"],
        format_func=lambda x: {
            "S": "Small",
            "M": "Medium",
            "L": "Large"
        }[x]
    )

    employee_residence = st.selectbox(
        "Employee Residence",
        categorical_options["employee_residence"]
    )


# =====================================================
# 9. ADDITIONAL INFORMATION
# =====================================================

st.header("3. Additional Information")

col5, col6 = st.columns(2)

with col5:

    benefits_score = st.slider(
        "Benefits Score",
        min_value=5.0,
        max_value=10.0,
        value=float(default_values["benefits_score"]),
        step=0.1
    )

    job_description_length = st.number_input(
        "Job Description Length",
        min_value=500,
        max_value=2499,
        value=int(default_values["job_description_length"])
    )


with col6:

    posting_year = st.number_input(
        "Posting Year",
        min_value=2020,
        max_value=2035,
        value=int(default_values["posting_year"])
    )

    posting_month = st.selectbox(
        "Posting Month",
        list(range(1, 13)),
        index=int(default_values["posting_month"]) - 1
    )


posting_day = st.number_input(
    "Posting Day",
    min_value=1,
    max_value=31,
    value=int(default_values["posting_day"])
)

application_duration = st.number_input(
    "Application Duration (Days)",
    min_value=14,
    max_value=74,
    value=int(default_values["application_duration"])
)


# =====================================================
# 10. SKILLS SELECTION
# =====================================================

st.header("4. Required Skills")

st.write("Select the skills required for this job.")

skill_columns = [
    col for col in feature_columns
    if col.startswith("skill_")
]

skill_names = [
    col.replace("skill_", "")
    for col in skill_columns
]

selected_skills = []

skill_layout = st.columns(3)

for i, skill in enumerate(skill_names):

    with skill_layout[i % 3]:

        selected = st.checkbox(skill)

        if selected:
            selected_skills.append(skill)


# =====================================================
# 11. PREPARE INPUT DATA
# =====================================================

input_data = {}

input_data["job_title"] = job_title

input_data["salary_currency"] = salary_currency

input_data["experience_level"] = (
    experience_mapping[experience_level]
)

input_data["employment_type"] = employment_type

input_data["company_location"] = company_location

input_data["company_size"] = (
    company_size_mapping[company_size]
)

input_data["employee_residence"] = employee_residence

input_data["remote_ratio"] = remote_ratio

input_data["education_required"] = (
    education_mapping[education_required]
)

input_data["years_experience"] = years_experience

input_data["industry"] = industry

input_data["job_description_length"] = (
    job_description_length
)

input_data["benefits_score"] = benefits_score

input_data["company_name"] = company_name

input_data["posting_year"] = posting_year

input_data["posting_month"] = posting_month

input_data["posting_day"] = posting_day

input_data["application_duration"] = (
    application_duration
)

input_data["skills_count"] = len(selected_skills)


# Add binary skill features

for skill_col in skill_columns:

    skill_name = skill_col.replace("skill_", "")

    input_data[skill_col] = int(
        skill_name in selected_skills
    )


# =====================================================
# 12. PREDICTION
# =====================================================

st.divider()

st.header("5. Salary Prediction")

if st.button(
    "Predict Salary 💰",
    type="primary",
    use_container_width=True
):

    try:

        # Create DataFrame in exact training column order

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Check input columns

        if input_df.isnull().sum().sum() > 0:

            st.error("Input contains missing values.")

            st.stop()

        # Apply preprocessing

        processed_input = preprocessor.transform(
            input_df
        )

        # Predict salary

        prediction = xgb_model.predict(
            processed_input
        )[0]

        # Display prediction

        st.success(
            "Salary Prediction Completed Successfully!"
        )

        st.metric(
            label="Predicted Annual Salary",
            value=f"${prediction:,.2f} USD"
        )

        st.write(
            "Estimated Monthly Salary:",
            f"${prediction / 12:,.2f} USD"
        )

        st.caption(
            "This is an estimated salary based on "
            "the trained XGBoost regression model."
        )

    except Exception as e:

        st.error("Prediction Failed!")

        st.exception(e)


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Job Salary Prediction | "
    "Machine Learning Project | "
    "Powered by XGBoost"
)
