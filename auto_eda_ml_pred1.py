import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, r2_score

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR

# --------------------------------------------------
# APP HEADER
# --------------------------------------------------
st.set_page_config(page_title="AutoML Dashboard", layout="wide")
st.title("🤖 AutoML Dashboard – Unified Version")


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------
st.header("📂 Upload Your Dataset")

uploaded = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.session_state.df = df
    st.success("Dataset uploaded successfully!")
    st.write(df.head())
else:
    st.stop()

df = st.session_state.df

# SECTION 2 – PREPROCESSING
# --------------------------------------------------
with st.expander("🛠 Data Preprocessing", expanded=False):

    st.write("### 👀 Before Cleaning")
    st.write(df.head())

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    st.subheader("⚙ Missing Value Treatment")

    num_strategy = st.radio("Numeric Strategy", ["Mean", "Median"], horizontal=True)
    cat_strategy = st.radio("Categorical Strategy", ["Mode"], horizontal=True)

    # Numeric imputation
    if num_strategy == "Mean":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    else:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Categorical imputation
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    st.success("Missing values treated successfully!")

    st.subheader("📌 Encoding Categorical Columns")
    df_encoded = pd.get_dummies(df)

    st.subheader("📏 Scaling (optional)")
    scale = st.checkbox("Apply Standard Scaling")

    if scale:
        scaler = StandardScaler()
    else:
        scaler = None

    df_scaled = df_encoded.copy()

    if scale:
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        st.success("Scaling applied successfully.")

    st.write("### ✅ After Preprocessing")
    st.write(df_scaled.head())

    st.session_state.cleaned_df = df_scaled

    csv = df_scaled.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Cleaned Dataset", csv, "cleaned_dataset.csv")




# --------------------------------------------------
# SECTION 1 – EDA
# --------------------------------------------------
with st.expander("📊 Exploratory Data Analysis", expanded=False):

    st.subheader("🔹 Dataset Summary")
    st.write(df.describe())

    st.subheader("🔹 Missing Values")
    st.write(df.isnull().sum())

    st.subheader("🔹 Data Types")
    st.write(df.dtypes)

    st.subheader("🔹 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=True)
    st.pyplot(fig)

    st.subheader("📦 Distribution of Numeric Columns")
    num_cols = df.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        fig, ax = plt.subplots()
        sns.histplot(df[col], kde=True, ax=ax)
        ax.set_title(f"Distribution of {col}")
        st.pyplot(fig)




# --------------------------------------------------
# SECTION 3 – INSIGHTS
# --------------------------------------------------
with st.expander("📈 Insights & Visualizations", expanded=False):

    st.subheader("Create Visual Insights")

    col1 = st.selectbox("Select X Variable", df.columns)
    col2 = st.selectbox("Select Y Variable", df.columns)

    chart = st.selectbox("Select Chart Type", ["Scatterplot", "Boxplot", "Bar Chart", "Line Chart"])

    fig, ax = plt.subplots(figsize=(8, 5))

    if chart == "Scatterplot":
        sns.scatterplot(x=df[col1], y=df[col2], ax=ax)
    elif chart == "Boxplot":
        sns.boxplot(x=df[col1], y=df[col2], ax=ax)
    elif chart == "Bar Chart":
        sns.barplot(x=df[col1], y=df[col2], ax=ax)
    else:
        sns.lineplot(x=df[col1], y=df[col2], ax=ax)

    st.pyplot(fig)



# --------------------------------------------------
# SECTION 4 – ML MODELS
# --------------------------------------------------
with st.expander("🤖 Machine Learning Model Training", expanded=True):

    cleaned_df = st.session_state.cleaned_df.copy()

    st.subheader("🎯 Select Target Variable")
    target = st.selectbox("Select target column", cleaned_df.columns)

    X = cleaned_df.drop(target, axis=1)
    y_raw = df[target]

    # detect problem type
    problem = "classification" if y_raw.dtype == "object" or len(y_raw.unique()) <= 20 else "regression"
    st.info(f"Detected Problem Type: **{problem.upper()}**")

    # encode target for classification
    if problem == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
    else:
        y = y_raw

    # train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # models
    models = {
        "Random Forest": RandomForestClassifier() if problem=="classification" else RandomForestRegressor(),
        "Logistic Regression": LogisticRegression(max_iter=500) if problem=="classification" else LinearRegression(),
        "SVM": SVC() if problem=="classification" else SVR(),
    }

    st.subheader("📌 Model Performance Comparison")
    results = {}

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = accuracy_score(y_test, preds) if problem=="classification" else r2_score(y_test, preds)
        except:
            score = 0
        results[name] = score

    result_df = pd.DataFrame(results.items(), columns=["Model", "Score"])
    st.bar_chart(result_df.set_index("Model"))

    best_model = max(results, key=results.get)
    best_score = results[best_model]

    st.success(f"🏆 Best Model: **{best_model}** with Score: {best_score:.4f}")



# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------
with st.expander("📄 Final Report", expanded=True):

    report = f"""
AUTO ML FINAL REPORT
====================

📌 Best Model: {best_model}
📌 Problem Type: {problem}
📌 Model Score: {best_score}

📊 Dataset Shape: {df.shape}

🔧 Preprocessing:
- Numeric Imputation: {num_strategy}
- Categorical Imputation: Mode
- Scaling Applied: {scale}

🧩 Columns Used:
{list(cleaned_df.columns)}

    """

    st.text(report)
    st.download_button("📥 Download Final Report", report, "final_report.txt")
