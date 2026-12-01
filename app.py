
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from src.train_model import train_models
from src.prediction import predict_customer, load_saved_model


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="FinGuard AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ FinGuard AI")
st.subheader("Customer Churn & Credit Risk Predictor")

st.write(
    "AI-powered customer analytics for churn "
    "and credit default risk prediction."
)


# --------------------------------
# SAMPLE DATA
# --------------------------------

@st.cache_data
def generate_data():

    np.random.seed(42)
    n = 1200

    df = pd.DataFrame({
        "Age": np.random.randint(18, 70, n),
        "Tenure": np.random.randint(1, 72, n),
        "Monthly_Charges": np.random.randint(20, 200, n),
        "Support_Calls": np.random.randint(0, 10, n),
        "Payment_Delays": np.random.randint(0, 8, n),
        "Transaction_Count": np.random.randint(1, 100, n),
        "Credit_Score": np.random.randint(300, 850, n),
        "Loan_Amount": np.random.randint(5000, 100000, n),
        "Income": np.random.randint(15000, 150000, n),
        "Contract_Type": np.random.choice(
            ["Monthly", "Yearly", "Two-Year"], n
        ),
        "Payment_Method": np.random.choice(
            ["Card", "UPI", "Bank Transfer", "Cash"], n
        )
    })

    churn_score = (
        (df["Support_Calls"] > 5).astype(int)
        + (df["Payment_Delays"] > 3).astype(int)
        + (df["Tenure"] < 12).astype(int)
        + (df["Contract_Type"] == "Monthly").astype(int)
    )

    default_score = (
        (df["Credit_Score"] < 550).astype(int)
        + (df["Payment_Delays"] > 3).astype(int)
        + (df["Loan_Amount"] > df["Income"] * 0.8).astype(int)
    )

    df["Churn"] = (
        churn_score + np.random.normal(0, 1, n) > 2.3
    ).astype(int)

    df["Loan_Default"] = (
        default_score + np.random.normal(0, 1, n) > 1.8
    ).astype(int)

    return df


if "data" not in st.session_state:
    st.session_state.data = generate_data()


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("FinGuard AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Upload",
        "Model Training",
        "Model Evaluation",
        "Risk Prediction"
    ]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Customer CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        st.session_state.data = pd.read_csv(uploaded_file)
    except Exception as error:
        st.sidebar.error(str(error))

df = st.session_state.data.copy()


# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.header("Business Analytics Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(df))
    col2.metric("Total Features", df.shape[1] - 2)
    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Customer Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Churn Distribution")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Churn", ax=ax)
    ax.set_title("Customer Churn Distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")

    numeric = df.select_dtypes(include=np.number)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------
# DATA UPLOAD
# --------------------------------

elif page == "Data Upload":

    st.header("Data Upload & Cleaning")

    st.dataframe(df.head(20), use_container_width=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))
    col3.metric("Duplicates", int(df.duplicated().sum()))

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().to_frame("Missing Values")
    )

    if st.button("Clean Dataset"):

        cleaned = df.drop_duplicates().copy()

        st.session_state.data = cleaned

        st.success("Duplicate records removed!")

        st.dataframe(cleaned.head(20))

    st.info(
        "Numeric missing values are filled using median "
        "imputation, while categorical missing values use "
        "the most frequent value during model training."
    )

    st.download_button(
        "Download Cleaned Dataset",
        df.drop_duplicates().to_csv(index=False),
        "cleaned_customer_data.csv",
        "text/csv"
    )


# --------------------------------
# MODEL TRAINING
# --------------------------------

elif page == "Model Training":

    st.header("Machine Learning Model Training")

    targets = [
        col for col in df.columns
        if df[col].nunique(dropna=True) == 2
    ]

    if not targets:
        st.error("No binary target column found in the dataset.")

    else:

        target = st.selectbox(
            "Select Prediction Target",
            targets
        )

        if st.button("Train All Models"):

            try:

                with st.spinner("Training machine learning models..."):

                    models, results, X_test, y_test, encoder, best = (
                        train_models(df, target)
                    )

                    st.session_state.models = models
                    st.session_state.results = results
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.encoder = encoder
                    st.session_state.target = target
                    st.session_state.best_model = best

                st.success("All models trained successfully!")

                st.subheader("Model Comparison")

                st.dataframe(
                    results.round(4),
                    use_container_width=True
                )

                st.success(f"Best Model: {best}")

                st.download_button(
                    "Download Model Results",
                    results.to_csv(index=False),
                    "model_results.csv",
                    "text/csv"
                )

            except Exception as error:
                st.error(f"Training Error: {error}")


# --------------------------------
# MODEL EVALUATION
# --------------------------------

elif page == "Model Evaluation":

    st.header("Model Evaluation")

    if "models" not in st.session_state:

        st.warning("Please train models first.")

    else:

        results = st.session_state.results

        st.subheader("Performance Metrics")

        st.dataframe(results.round(4), use_container_width=True)

        st.subheader("F1 Score Comparison")

        fig, ax = plt.subplots()
        sns.barplot(
            data=results,
            x="Model",
            y="F1 Score",
            ax=ax
        )
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig)
        plt.close(fig)

        selected = st.selectbox(
            "Select Model",
            list(st.session_state.models.keys())
        )

        model = st.session_state.models[selected]

        X_test = st.session_state.X_test
        y_test = st.session_state.y_test

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_test, predictions)

        fig, ax = plt.subplots()

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            predictions,
            zero_division=0
        )

        st.text(report)

        st.metric(
            "ROC-AUC",
            f"{roc_auc_score(y_test, probabilities):.4f}"
        )

        st.subheader("Top 10 Risk Drivers")

        importance = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=3,
            random_state=42
        )

        importance_df = pd.DataFrame({
            "Feature": X_test.columns,
            "Importance": importance.importances_mean
        }).sort_values(
            "Importance", ascending=False
        )

        fig, ax = plt.subplots()

        sns.barplot(
            data=importance_df.head(10),
            x="Importance",
            y="Feature",
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)


# --------------------------------
# RISK PREDICTION
# --------------------------------

elif page == "Risk Prediction":

    st.header("Individual Customer Risk Prediction")

    if not os.path.exists("models/best_model.pkl"):

        st.warning(
            "Please train the models first to save the best model."
        )

    else:

        try:

            bundle = load_saved_model()

            X_test = st.session_state.get("X_test")

            if X_test is None:

                st.info(
                    "The saved model is available. "
                    "Please retrain the model in this session "
                    "to load test customer records."
                )

            else:

                index = st.selectbox(
                    "Select Customer",
                    X_test.index.tolist()
                )

                if st.button("Predict Customer Risk"):

                    customer = X_test.loc[[index]]

                    result = predict_customer(customer, bundle)

                    st.subheader("Customer Profile")
                    st.dataframe(customer)

                    st.metric(
                        "Positive-Class Probability",
                        f"{result['risk_probability'] * 100:.2f}%"
                    )

                    st.write(
                        "Predicted Class:",
                        result["predicted_class"]
                    )

                    if result["prediction"] == 1:
                        st.error("HIGH RISK – Positive class predicted")
                    else:
                        st.success("LOW RISK – Negative class predicted")

                    st.caption(
                        "Educational prediction only. "
                        "This is not a financial decision."
                    )

        except Exception as error:
            st.error(f"Prediction Error: {error}")


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "FinGuard AI | Customer Churn & Credit Risk Predictor | "
    "Supervised Machine Learning Project"
)
