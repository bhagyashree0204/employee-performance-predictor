import io
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------
@st.cache_data
def generate_synthetic_employee_data(n_rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic HR dataset for portfolio/demo use."""
    rng = np.random.default_rng(random_state)

    departments = ["HR", "IT", "Sales", "Finance", "Marketing", "Operations"]
    education_levels = ["Diploma", "Bachelor", "Master", "PhD"]
    job_roles = ["Analyst", "Executive", "Manager", "Specialist", "Associate"]
    work_modes = ["Onsite", "Hybrid", "Remote"]

    df = pd.DataFrame({
        "employee_id": [f"EMP{1000+i}" for i in range(n_rows)],
        "age": rng.integers(22, 60, n_rows),
        "gender": rng.choice(["Male", "Female"], n_rows),
        "department": rng.choice(departments, n_rows),
        "job_role": rng.choice(job_roles, n_rows),
        "education_level": rng.choice(education_levels, n_rows, p=[0.12, 0.50, 0.30, 0.08]),
        "work_mode": rng.choice(work_modes, n_rows, p=[0.45, 0.40, 0.15]),
        "years_experience": rng.integers(0, 25, n_rows),
        "years_at_company": rng.integers(0, 15, n_rows),
        "monthly_salary": rng.integers(25000, 180000, n_rows),
        "training_hours": rng.integers(0, 120, n_rows),
        "projects_completed": rng.integers(0, 20, n_rows),
        "attendance_rate": rng.uniform(70, 100, n_rows).round(2),
        "overtime_hours": rng.integers(0, 60, n_rows),
        "satisfaction_score": rng.uniform(1, 10, n_rows).round(2),
        "last_promotion_years": rng.integers(0, 10, n_rows),
    })

    df["years_at_company"] = np.minimum(df["years_at_company"], df["years_experience"])

    dept_weight = {
        "IT": 1.2,
        "Sales": 1.1,
        "Finance": 1.0,
        "Marketing": 0.95,
        "Operations": 0.9,
        "HR": 0.88,
    }

    education_weight = {
        "Diploma": 0.6,
        "Bachelor": 1.0,
        "Master": 1.15,
        "PhD": 1.25,
    }

    role_weight = {
        "Associate": 0.85,
        "Analyst": 1.0,
        "Executive": 1.05,
        "Specialist": 1.1,
        "Manager": 1.2,
    }

    raw_score = (
        df["years_experience"] * 1.4
        + df["training_hours"] * 0.08
        + df["projects_completed"] * 1.2
        + df["attendance_rate"] * 0.25
        + df["satisfaction_score"] * 1.8
        - df["overtime_hours"] * 0.05
        - df["last_promotion_years"] * 0.45
        + df["department"].map(dept_weight) * 4
        + df["education_level"].map(education_weight) * 3
        + df["job_role"].map(role_weight) * 3
        + rng.normal(0, 4, n_rows)
    )

    df["performance_score"] = raw_score.round(2)

    low_threshold = np.percentile(df["performance_score"], 33)
    high_threshold = np.percentile(df["performance_score"], 66)

    def label_score(x: float) -> str:
        if x <= low_threshold:
            return "Low"
        elif x <= high_threshold:
            return "Medium"
        return "High"

    df["performance_label"] = df["performance_score"].apply(label_score)

    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    """Train a classification pipeline and return artifacts."""
    model_df = df.copy()

    X = model_df.drop(columns=["employee_id", "performance_score", "performance_label"])
    y = model_df["performance_label"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median"))
                ]),
                numeric_cols
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_cols
            ),
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True
    )

    return {
        "model": model,
        "label_encoder": label_encoder,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_input_columns": X.columns.tolist(),
    }


def create_prediction_input() -> pd.DataFrame:
    """Build a single-row dataframe from form input."""
    with st.form("prediction_form"):
        st.subheader("Employee Prediction Form")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.slider("Age", 22, 60, 30)
            gender = st.selectbox("Gender", ["Male", "Female"])
            department = st.selectbox("Department", ["HR", "IT", "Sales", "Finance", "Marketing", "Operations"])
            job_role = st.selectbox("Job Role", ["Analyst", "Executive", "Manager", "Specialist", "Associate"])
            education_level = st.selectbox("Education Level", ["Diploma", "Bachelor", "Master", "PhD"])

        with c2:
            work_mode = st.selectbox("Work Mode", ["Onsite", "Hybrid", "Remote"])
            years_experience = st.slider("Years of Experience", 0, 25, 5)
            years_at_company = st.slider("Years at Company", 0, 15, 3)
            monthly_salary = st.number_input("Monthly Salary", min_value=25000, max_value=300000, value=50000, step=5000)
            training_hours = st.slider("Training Hours", 0, 120, 20)

        with c3:
            projects_completed = st.slider("Projects Completed", 0, 20, 5)
            attendance_rate = st.slider("Attendance Rate", 70.0, 100.0, 92.0)
            overtime_hours = st.slider("Overtime Hours", 0, 60, 10)
            satisfaction_score = st.slider("Satisfaction Score", 1.0, 10.0, 7.0)
            last_promotion_years = st.slider("Years Since Last Promotion", 0, 10, 2)

        submitted = st.form_submit_button("Predict Performance")

    if submitted:
        input_df = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "department": department,
            "job_role": job_role,
            "education_level": education_level,
            "work_mode": work_mode,
            "years_experience": years_experience,
            "years_at_company": years_at_company,
            "monthly_salary": monthly_salary,
            "training_hours": training_hours,
            "projects_completed": projects_completed,
            "attendance_rate": attendance_rate,
            "overtime_hours": overtime_hours,
            "satisfaction_score": satisfaction_score,
            "last_promotion_years": last_promotion_years,
        }])
        return input_df

    return pd.DataFrame()


def plot_label_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    df["performance_label"].value_counts().plot(kind="bar", ax=ax)
    ax.set_title("Performance Label Distribution")
    ax.set_xlabel("Performance Label")
    ax.set_ylabel("Count")
    st.pyplot(fig)


def plot_department_vs_performance(df: pd.DataFrame):
    pivot = pd.crosstab(df["department"], df["performance_label"])
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Department vs Performance Label")
    ax.set_xlabel("Department")
    ax.set_ylabel("Employee Count")
    plt.xticks(rotation=45)
    st.pyplot(fig)


def plot_salary_vs_score(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["monthly_salary"], df["performance_score"])
    ax.set_title("Monthly Salary vs Performance Score")
    ax.set_xlabel("Monthly Salary")
    ax.set_ylabel("Performance Score")
    st.pyplot(fig)


def plot_confusion(cm: np.ndarray, labels: list):
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(im)
    st.pyplot(fig)


def get_prediction_reason(input_df: pd.DataFrame) -> list:
    reasons = []
    row = input_df.iloc[0]

    if row["training_hours"] >= 60:
        reasons.append("High training hours improve capability development.")
    if row["projects_completed"] >= 8:
        reasons.append("Strong project completion count indicates delivery strength.")
    if row["attendance_rate"] >= 95:
        reasons.append("Excellent attendance is positively linked with consistency.")
    if row["satisfaction_score"] >= 8:
        reasons.append("High satisfaction often supports better engagement and performance.")
    if row["years_experience"] >= 8:
        reasons.append("Good experience level suggests maturity in role execution.")
    if row["last_promotion_years"] >= 5:
        reasons.append("Long gap since promotion may require HR review or growth planning.")
    if row["overtime_hours"] >= 35:
        reasons.append("High overtime may signal burnout risk despite output.")

    if not reasons:
        reasons.append("Prediction is based on a balanced combination of the employee attributes entered.")

    return reasons


def make_downloadable_model(model_artifacts):
    buffer = io.BytesIO()
    pickle.dump(model_artifacts, buffer)
    buffer.seek(0)
    return buffer


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("HR Control Panel")
page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Dataset Explorer",
        "EDA & HR Insights",
        "Model Performance",
        "Predict Employee Performance",
        "Export Assets",
    ]
)

st.sidebar.markdown("---")
source_option = st.sidebar.selectbox(
    "Dataset Source",
    ["Synthetic Demo Data", "Upload CSV"]
)
row_count = st.sidebar.slider("Synthetic employee count", 200, 3000, 1000, 100)

uploaded_file = None
if source_option == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload employee CSV", type=["csv"])


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
if source_option == "Upload CSV" and uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("CSV uploaded successfully.")
else:
    df = generate_synthetic_employee_data(n_rows=row_count)

required_columns = {
    "employee_id", "age", "gender", "department", "job_role", "education_level",
    "work_mode", "years_experience", "years_at_company", "monthly_salary",
    "training_hours", "projects_completed", "attendance_rate", "overtime_hours",
    "satisfaction_score", "last_promotion_years", "performance_score", "performance_label"
}

missing_columns = required_columns - set(df.columns)
if missing_columns:
    st.error("The dataset is missing required columns: " + ", ".join(sorted(missing_columns)))
    st.stop()

model_artifacts = train_model(df)
model = model_artifacts["model"]
label_encoder = model_artifacts["label_encoder"]

st.title("📊 Employee Performance Predictor")
st.caption("Industry-style HR analytics dashboard built with Streamlit and machine learning.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Employees", len(df))
col2.metric("Avg Salary", f"₹ {int(df['monthly_salary'].mean()):,}")
col3.metric("Avg Training Hours", f"{df['training_hours'].mean():.1f}")
col4.metric("Model Accuracy", f"{model_artifacts['accuracy'] * 100:.2f}%")


# --------------------------------------------------
# PAGES
# --------------------------------------------------
if page == "Dashboard Overview":
    st.subheader("Business Summary")

    left, right = st.columns([1.2, 1])

    with left:
        st.write(
            "This dashboard simulates how HR teams can use analytics and machine learning "
            "to monitor employee performance, identify high performers, and support training decisions."
        )
        st.dataframe(df.head(10), use_container_width=True)

    with right:
        perf_counts = df["performance_label"].value_counts()
        st.metric("High Performers", int(perf_counts.get("High", 0)))
        st.metric("Medium Performers", int(perf_counts.get("Medium", 0)))
        st.metric("Low Performers", int(perf_counts.get("Low", 0)))

    st.markdown("### Key HR Use Cases")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("Identify employees ready for promotion or leadership roles.")
    with c2:
        st.warning("Detect employees needing training, support, or closer review.")
    with c3:
        st.success("Support fair, data-driven workforce decisions.")

elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer")

    st.dataframe(df, use_container_width=True)

    st.markdown("### Quick Filtering")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        dept_filter = st.multiselect(
            "Department",
            options=sorted(df["department"].unique()),
            default=sorted(df["department"].unique())
        )
    with filter_col2:
        perf_filter = st.multiselect(
            "Performance Label",
            options=sorted(df["performance_label"].unique()),
            default=sorted(df["performance_label"].unique())
        )

    filtered_df = df[
        (df["department"].isin(dept_filter)) &
        (df["performance_label"].isin(perf_filter))
    ]
    st.write(f"Filtered rows: {len(filtered_df)}")
    st.dataframe(filtered_df, use_container_width=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Dataset",
        data=csv_bytes,
        file_name="filtered_employee_data.csv",
        mime="text/csv"
    )

elif page == "EDA & HR Insights":
    st.subheader("EDA & HR Insights")

    a, b = st.columns(2)
    with a:
        plot_label_distribution(df)
    with b:
        plot_department_vs_performance(df)

    c, d = st.columns(2)
    with c:
        plot_salary_vs_score(df)
    with d:
        st.markdown("### Key Findings")
        top_dept = df[df["performance_label"] == "High"]["department"].value_counts().idxmax()
        st.write(f"- Department with most high performers: **{top_dept}**")
        st.write(f"- Average attendance rate: **{df['attendance_rate'].mean():.2f}%**")
        st.write(f"- Average satisfaction score: **{df['satisfaction_score'].mean():.2f}/10**")
        st.write(f"- Median experience: **{df['years_experience'].median():.0f} years**")
        st.write(
            "- HR action idea: combine low performance, low satisfaction, and low training hours "
            "to identify employees needing development plans."
        )
elif page == "Model Performance":
    st.subheader("Model Performance")

    st.metric("Classification Accuracy", f"{model_artifacts['accuracy'] * 100:.2f}%")

    labels = list(label_encoder.classes_)
    plot_confusion(model_artifacts["confusion_matrix"], labels)

    report_df = pd.DataFrame(model_artifacts["classification_report"]).transpose()
    st.markdown("### Classification Report")
    st.dataframe(report_df, use_container_width=True)

    st.markdown("### Feature Importance")

    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    }).sort_values("Importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(importance_df["Feature"], importance_df["Importance"])
    ax.invert_yaxis()
    ax.set_title("Top 15 Important Features")
    ax.set_xlabel("Importance Score")
    st.pyplot(fig)

    st.markdown("### Interview Talking Point")
    st.code(
        "The model uses a preprocessing + Random Forest pipeline, with one-hot encoding for "
        "categorical features and stratified train-test split for balanced evaluation.",
        language="text"
    )
elif page == "Predict Employee Performance":
    st.subheader("Predict Employee Performance")
    input_df = create_prediction_input()

    if not input_df.empty:
        pred_encoded = model.predict(input_df)[0]
        pred_label = label_encoder.inverse_transform([pred_encoded])[0]
        pred_proba = model.predict_proba(input_df)[0]

        st.markdown("### Prediction Result")
        result_col1, result_col2 = st.columns([1, 1.2])

        with result_col1:
            if pred_label == "High":
                st.success(f"Predicted Performance: {pred_label}")
            elif pred_label == "Medium":
                st.warning(f"Predicted Performance: {pred_label}")
            else:
                st.error(f"Predicted Performance: {pred_label}")

            st.write("### Class Probabilities")
            proba_df = pd.DataFrame({
                "Performance Class": label_encoder.classes_,
                "Probability": pred_proba
            })
            st.dataframe(proba_df, use_container_width=True)

        with result_col2:
            st.write("### HR Interpretation")
            for reason in get_prediction_reason(input_df):
                st.write(f"- {reason}")

            if pred_label == "High":
                st.info("Suggested action: Consider this employee for leadership pipeline, incentives, or retention planning.")
            elif pred_label == "Medium":
                st.info("Suggested action: Monitor regularly and provide focused upskilling to improve outcomes.")
            else:
                st.info("Suggested action: Create a support plan covering training, manager feedback, and engagement review.")

        st.markdown("### Submitted Employee Record")
        st.dataframe(input_df, use_container_width=True)

elif page == "Export Assets":
    st.subheader("Export Assets")
    st.write("Download the current synthetic/uploaded dataset and trained model artifacts.")

    dataset_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Current Dataset",
        data=dataset_bytes,
        file_name="employee_performance_dataset.csv",
        mime="text/csv"
    )

    model_buffer = make_downloadable_model(model_artifacts)
    st.download_button(
        "Download Trained Model",
        data=model_buffer,
        file_name="employee_performance_model.pkl",
        mime="application/octet-stream"
    )

    st.markdown("### What to upload to GitHub")
    st.write("- `streamlit_app.py`")
    st.write("- `requirements.txt`")
    st.write("- sample dataset CSV")
    st.write("- screenshots of each dashboard page")
    st.write("- updated README with dashboard section")