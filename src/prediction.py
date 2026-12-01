
import joblib
import pandas as pd


def load_saved_model(path="models/best_model.pkl"):
    """Load the saved best model."""
    return joblib.load(path)


def predict_customer(customer_data, model_bundle=None):
    """Predict the positive-class probability for a customer."""

    if model_bundle is None:
        model_bundle = load_saved_model()

    model = model_bundle["model"]

    required_features = model_bundle["features"]

    customer_data = customer_data[required_features]

    prediction = model.predict(customer_data)[0]

    probability = model.predict_proba(customer_data)[0, 1]

    positive_class = model_bundle["classes"][1]

    return {
        "prediction": int(prediction),
        "risk_probability": float(probability),
        "predicted_class": str(positive_class),
        "model_name": model_bundle["model_name"]
    }
