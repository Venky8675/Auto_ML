import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR

st.set_page_config(page_title="AutoML Prediction App", layout="wide")

# Title
st.title("🤖 AutoML Prediction Dashboard")
st.write("Upload a CSV file to automatically build models & predict new values.")

# Upload dataset
uploaded_file = st.file_uploader("📂 Upload CSV Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📌 Dataset Preview")
    st.write(df.head())

    st.subheader("📊 Dataset Summary")
    st.write(df.describe())

    # Select target column
    target_column = st.selectbox("🎯 Select the Target Column", df.columns)

    if target_column:
        # Separate features and target
        X_raw = df.drop(target_column, axis=1)
        y_raw = df[target_column]

        # Detect classification or regression
        problem_type = "classification" if y_raw.dtype == object or len(y_raw.unique()) <= 20 else "regression"
        st.info(f"📌 Detected Problem Type: **{problem_type.upper()}**")

        # Encode categorical target (if classification)
        if problem_type == "classification":
            le = LabelEncoder()
            y = le.fit_transform(y_raw)
        else:
            y = y_raw

        # One-hot encode features for training
        X = pd.get_dummies(X_raw)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        st.subheader("🤖 Model Comparison")

        # Model selection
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

        model_scores = {}

        # Train & evaluate models
        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                if problem_type == "classification":
                    score = accuracy_score(y_test, preds)
                else:
                    score = r2_score(y_test, preds)

                model_scores[name] = score
            except:
                model_scores[name] = 0  # Skip incompatible models

        # Show comparison chart
        score_df = pd.DataFrame(model_scores.items(), columns=["Model", "Score"])
        st.bar_chart(score_df.set_index("Model"))

        # Best model
        best_model_name = score_df.loc[score_df["Score"].idxmax(), "Model"]
        best_model = models[best_model_name]
        st.success(f"🏆 Best Model Selected: **{best_model_name}**")

        # Feature importance (Random Forest only)
        st.subheader("🔥 Feature Importance")
        if "Random Forest" in models:
            rf = models["Random Forest"]
            rf.fit(X_train, y_train)

            importances = rf.feature_importances_
            feature_df = pd.DataFrame({"Feature": X.columns, "Importance": importances})
            feature_df = feature_df.sort_values(by="Importance", ascending=False)

            st.write(feature_df)

            fig, ax = plt.subplots(figsize=(8, 6))
            sns.barplot(data=feature_df.head(10), y="Feature", x="Importance", ax=ax)
            st.pyplot(fig)

        # Correlation heatmap
        st.subheader("📉 Correlation Heatmap")

        df_corr = pd.get_dummies(df)
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.heatmap(df_corr.corr(), cmap="coolwarm", ax=ax2)
        st.pyplot(fig2)

        # ---------------------------------------
        # PREDICTION PANEL (CLEAN UI)
        # ---------------------------------------
        st.subheader("🔮 Predict with Best Model")

        user_input = {}

        # Show only original attributes (no encoded columns)
        for col in X_raw.columns:

            # Numeric input
            if X_raw[col].dtype in ["int64", "float64"]:
                default_value = float(X_raw[col].mean())
                value = st.number_input(f"Enter value for **{col}**", value=default_value)
                user_input[col] = value

            # Categorical dropdown
            else:
                options = X_raw[col].unique().tolist()
                value = st.selectbox(f"Select value for **{col}**", options)
                user_input[col] = value

        if st.button("Predict"):
            input_df = pd.DataFrame([user_input])

            # One-hot encode input
            input_encoded = pd.get_dummies(input_df)

            # Align columns with training dataset
            input_encoded = input_encoded.reindex(columns=X.columns, fill_value=0)

            pred = best_model.predict(input_encoded)[0]

            if problem_type == "classification":
                pred_label = le.inverse_transform([int(pred)])[0]
                st.success(f"### 🎯 Predicted Class: **{pred_label}**")
            else:
                st.success(f"### 📈 Predicted Value: **{pred}**")
