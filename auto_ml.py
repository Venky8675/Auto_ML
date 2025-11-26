import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="AutoML Prediction App", layout="wide")

# -------------------------------
# TITLE
# -------------------------------
st.title("🤖 AutoML Prediction Dashboard")
st.write("Upload a CSV file and let the app automatically build prediction models!")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📌 Dataset Preview")
    st.write(df.head())

    st.subheader("📊 Dataset Summary")
    st.write(df.describe())

    # -------------------------------
    # TARGET SELECTION
    # -------------------------------
    target_column = st.selectbox("🎯 Select the Target Column", df.columns)

    if target_column:
        X = df.drop(target_column, axis=1)
        y = df[target_column]

        # auto-detect problem type
        problem_type = (
            "classification"
            if y.dtype == "object" or len(y.unique()) <= 20
            else "regression"
        )
        st.info(f"📌 Detected Problem Type: **{problem_type.upper()}**")

        # encode categorical inputs
        df_encoded = pd.get_dummies(df)

        X = df_encoded.drop([col for col in df_encoded.columns if col.startswith(target_column)], axis=1)
        
        # Encode target if needed
        if problem_type == "classification":
            le = LabelEncoder()
            y = le.fit_transform(y)

        # -------------------------------
        # TRAIN-TEST SPLIT
        # -------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # -------------------------------
        # MODEL SELECTION
        # -------------------------------
        st.subheader("🤖 Model Training & Comparison")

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

        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            if problem_type == "classification":
                score = accuracy_score(y_test, preds)
            else:
                score = r2_score(y_test, preds)

            model_scores[name] = score

        # DISPLAY SCORES
        score_df = pd.DataFrame(model_scores.items(), columns=["Model", "Score"])
        st.write("### 📈 Model Comparison")
        st.bar_chart(score_df.set_index("Model"))

        best_model_name = score_df.loc[score_df["Score"].idxmax(), "Model"]
        best_model = models[best_model_name]

        st.success(f"🏆 Best Model: **{best_model_name}**")

        # -------------------------------
        # FEATURE IMPORTANCE (Random Forest)
        # -------------------------------
        st.subheader("🔥 Feature Importance")

        if "Random Forest" in models:
            rf = models["Random Forest"]
            rf.fit(X_train, y_train)

            importances = rf.feature_importances_
            feature_df = pd.DataFrame(
                {"Feature": X.columns, "Importance": importances}
            ).sort_values(by="Importance", ascending=False)

            st.write(feature_df)

            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=feature_df.head(10), x="Importance", y="Feature", ax=ax)
            st.pyplot(fig)
        
        # -------------------------------
        # CORRELATION HEATMAP
        # -------------------------------
        st.subheader("📉 Correlation Heatmap")

        fig2, ax2 = plt.subplots(figsize=(8, 5))
        sns.heatmap(df_encoded.corr(), cmap="coolwarm", ax=ax2)
        st.pyplot(fig2)

        # -------------------------------
        # PREDICTION PANEL
        # -------------------------------
        st.subheader("🔮 Predict with Best Model")

        user_input = {}

        for col in X.columns:
            val = st.text_input(f"Enter value for **{col}**:")
            # convert numerical inputs
            try:
                user_input[col] = float(val)
            except:
                user_input[col] = 0

        if st.button("Predict"):
            input_df = pd.DataFrame([user_input])
            input_df = input_df.reindex(columns=X.columns, fill_value=0)

            pred = best_model.predict(input_df)[0]

            if problem_type == "classification":
                pred_label = le.inverse_transform([int(pred)])[0]
                st.success(f"### 🎯 Predicted Class: **{pred_label}**")
            else:
                st.success(f"### 📈 Predicted Value: **{pred}**")
