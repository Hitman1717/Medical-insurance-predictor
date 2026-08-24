"""
train.py

Responsible for one thing: training the model and saving it,
so other scripts (evaluate.py, predict.py, app.py) can just load
the finished result instead of retraining every time.
"""

import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from data_loader import load_data
from preprocess import build_preprocessor


def train_model(data_path: str, model_out: str, preprocessor_out: str):
    """
    Full training flow: load data -> split -> preprocess -> fit -> save.
    """
    df = load_data(data_path)

    X = df.iloc[:, :-1]   # everything except 'charges'
    Y = df.iloc[:, -1]    # 'charges' only

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42  # fixed seed = reproducible results
    )

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_processed, Y_train)

    # Save both — predict.py/app.py need the SAME fitted preprocessor,
    # not a freshly created one, otherwise encoding will be inconsistent.
    joblib.dump(model, model_out)
    joblib.dump(preprocessor, preprocessor_out)

    print(f"Model saved to {model_out}")
    print(f"Preprocessor saved to {preprocessor_out}")

    return model, preprocessor, X_test, Y_test


if __name__ == "__main__":
    train_model(
        data_path="../data/insurance.csv",
        model_out="../models/model.pkl",
        preprocessor_out="../models/preprocessor.pkl"
    )
