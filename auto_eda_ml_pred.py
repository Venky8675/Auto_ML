import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR

st.set_page_config(page_title="AutoML Dashboard", layout="wide")

# Sidebar Menu
menu = st.sidebar.radio(
    "📌 Navigation Menu",
    ["Upload Dataset", "EDA", "Preprocessing", "Insights", "ML Predictions"]
)

# Session State
if "df" not in st.session_state:
    st.session_state.df = None


# ------------------------------
# PAGE 1: Upload Dataset
# ------------------------------
if menu == "Upload Dataset":
    st.title("📂 Upload Dataset")

    uploaded = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.session_state.df = df
        st.success("Dataset successfully uploaded!")
        st.write(df.head())

# Load dataset globally
df = st.session_state.df

# ------------------------------
# PAGE 3: Data Preprocessing
# ------------------------------
if menu == "Preprocessing":
    st.title("🛠 Data Preprocessing")

    if df is None:
        st.warning("Upload dataset first.")
    else:
        st.subheader("📌 Automatic Encoding & Scaling")

        st.write("### 👀 Before Preprocessing:")
        st.dataframe(df.head())

        # One-hot encode
        df_encoded = pd.get_dummies(df, drop_first=False)

        # Standard scaling numeric columns
        scaler = StandardScaler()
        df_scaled = df_encoded.copy()

        numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])

        st.write("### ✅ After Preprocessing:")
        st.dataframe(df_scaled.head())

        st.success("✨ Dataset has been encoded & scaled – ready for modeling.")

        # -------------------------------
        # Download cleaned dataset
        # -------------------------------
        st.subheader("⬇️ Download Cleaned Dataset")

        cleaned_csv = df_scaled.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="📥 Download Cleaned Dataset (CSV)",
            data=cleaned_csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )



# ------------------------------
# PAGE 2: EDA Section
# ------------------------------
if menu == "EDA":
    st.title("📊 Exploratory Data Analysis")

    if df is None:
        st.warning("Please upload a dataset first.")
    else:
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

        st.subheader("📦 Distribution of Each Numeric Column")
        num_cols = df.select_dtypes(include=['int64', 'float64']).columns
        for col in num_cols:
            fig, ax = plt.subplots()
            sns.histplot(df[col], kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")
            st.pyplot(fig)

        st.subheader("🔁 Pairplot (Optional)")
        if st.checkbox("Generate Pairplot (Slow for large datasets)"):
            fig = sns.pairplot(df)
            st.pyplot(fig)



# ------------------------------
# PAGE 4: Insights Section
# ------------------------------
if menu == "Insights":
    st.title("📈 Generate Insights Between Variables")

    if df is None:
        st.warning("Upload dataset first.")
    else:
        col1 = st.selectbox("Select X-axis Variable", df.columns)
        col2 = st.selectbox("Select Y-axis Variable", df.columns)

        chart_type = st.selectbox(
            "Choose Visualization Type",
            ["Scatterplot", "Boxplot", "Bar Chart", "Line Chart"]
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        if chart_type == "Scatterplot":
            sns.scatterplot(x=df[col1], y=df[col2], ax=ax)

        elif chart_type == "Boxplot":
            sns.boxplot(x=df[col1], y=df[col2], ax=ax)

        elif chart_type == "Bar Chart":
            sns.barplot(x=df[col1], y=df[col2], ax=ax)

        elif chart_type == "Line Chart":
            sns.lineplot(x=df[col1], y=df[col2], ax=ax)

        st.pyplot(fig)



# ------------------------------
# PAGE 5: ML Predictions
# ------------------------------
if menu == "ML Predictions":
    st.title("🤖 ML Model Training & Prediction")

    if df is None:
        st.warning("Upload dataset first.")
    else:
        st.subheader("🎯 Select Target Column")
        target = st.selectbox("Choose target variable", df.columns)

        X_raw = df.drop(target, axis=1)
        y_raw = df[target]

        # Detect task
        problem_type = "classification" if y_raw.dtype == object or len(y_raw.unique()) <= 20 else "regression"
        st.info(f"Detected Problem Type: **{problem_type.upper()}**")

        # Encode target
        if problem_type == "classification":
            le = LabelEncoder()
            y = le.fit_transform(y_raw)
        else:
            y = y_raw

        # Encode features
        X = pd.get_dummies(X_raw)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        st.subheader("🤖 Model Comparison")

        if problem_type == "classification":
            models = {
                "Random Forest": RandomForestClassifier(),
                "Logistic Regression": LogisticRegression(max_iter=500),
                "SVM": SVC()
            }
        else:
            models = {
                "Random Forest": RandomForestRegressor(),
                "Linear Regression": LinearRegression(),
                "SVR": SVR()
            }

        results = {}

        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                score = accuracy_score(y_test, preds) if problem_type == "classification" else r2_score(y_test, preds)
                results[name] = score
            except:
                results[name] = 0

        result_df = pd.DataFrame(results.items(), columns=["Model", "Score"])
        st.bar_chart(result_df.set_index("Model"))

        best_model_name = result_df.loc[result_df["Score"].idxmax(), "Model"]
        best_model = models[best_model_name]

        st.success(f"🏆 Best Model Selected: **{best_model_name}**")

        # FEATURE IMPORTANCE
        st.subheader("🔥 Feature Importance (RF)")
        if "Random Forest" in models:
            rf = models["Random Forest"]
            rf.fit(X_train, y_train)

            feat_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": rf.feature_importances_
            }).sort_values(by="Importance", ascending=False)

            st.write(feat_df.head(20))

            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=feat_df.head(15), x="Importance", y="Feature", ax=ax)
            st.pyplot(fig)

        # Prediction UI
        st.subheader("🔮 Predict with Best Model")

        user_input = {}

        for col in X_raw.columns:
            if X_raw[col].dtype in ["int64", "float64"]:
                value = st.number_input(f"{col}:", value=float(X_raw[col].mean()))
                user_input[col] = value
            else:
                options = X_raw[col].unique().tolist()
                value = st.selectbox(f"{col}:", options)
                user_input[col] = value

        if st.button("Predict"):
            input_df = pd.DataFrame([user_input])
            input_encoded = pd.get_dummies(input_df)
            input_encoded = input_encoded.reindex(columns=X.columns, fill_value=0)

            pred = best_model.predict(input_encoded)[0]

            if problem_type == "classification":
                pred = le.inverse_transform([int(pred)])[0]

            st.success(f"### 🎯 Prediction: **{pred}**")
