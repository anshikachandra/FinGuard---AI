
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline

from src.preprocessing import create_preprocessor


def train_models(df, target):

    df = df.drop_duplicates().dropna(subset=[target]).copy()

    X = df.drop(columns=[target])
    y_original = df[target]

    if y_original.nunique() != 2:
        raise ValueError("Target must have exactly two classes.")

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_original)

    if min(pd.Series(y).value_counts()) < 2:
        raise ValueError("Each class needs at least two records.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = create_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42
        )
    }

    trained_models = {}
    results = []

    for name, classifier in models.items():

        pipeline = ImbPipeline([
            ("preprocessor", preprocessor),
            ("oversampler", RandomOverSampler(random_state=42)),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        })

        trained_models[name] = pipeline

    results_df = pd.DataFrame(results)

    best_name = results_df.sort_values(
        "ROC-AUC", ascending=False
    ).iloc[0]["Model"]

    best_model = trained_models[best_name]

    os.makedirs("models", exist_ok=True)

    joblib.dump({
        "model": best_model,
        "target": target,
        "classes": encoder.classes_.tolist(),
        "features": X.columns.tolist(),
        "model_name": best_name
    }, "models/best_model.pkl")

    return (
        trained_models,
        results_df,
        X_test,
        y_test,
        encoder,
        best_name
    )
