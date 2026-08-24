"""
predict.py

Responsible for one thing: taking ONE new person's details
and returning a predicted charge, using the already-trained
model and preprocessor. This is what app.py (Streamlit) calls.
"""

import joblib
import pandas as pd


def load_artifacts(model_path="../models/model.pkl", preprocessor_path="../models/preprocessor.pkl"):
    """Load the trained model and fitted preprocessor from disk."""
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor


def predict_charge(model, preprocessor, age, sex, bmi, children, smoker, region) -> float:
    """
    Predict insurance charges for a single new person.
    """
    input_df = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }])

    input_processed = preprocessor.transform(input_df)
    prediction = model.predict(input_processed)

    return float(prediction[0])


if __name__ == "__main__":
    model, preprocessor = load_artifacts()
    result = predict_charge(
        model, preprocessor,
        age=30, sex='male', bmi=28.5, children=1, smoker='no', region='southeast'
    )
    print(f"Predicted charge: ${result:.2f}")
