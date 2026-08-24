"""
evaluate.py

Responsible for one thing: measuring how good the model is,
and producing the plots that explain WHY it performs the way it does.
"""

import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(Y_test, predictions) -> dict:
    """Calculate MAE, RMSE, and R2 for the model's predictions."""
    mae = mean_absolute_error(Y_test, predictions)
    rmse = mean_squared_error(Y_test, predictions) ** 0.5
    r2 = r2_score(Y_test, predictions)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def plot_predicted_vs_actual(Y_test, predictions, X_test, save_path=None):
    """
    Scatter plot of predicted vs actual charges, color-coded by
    smoker status, with a red y=x reference line.
    """
    colors = X_test['smoker'].map({'yes': 1, 'no': 0})

    plt.figure()
    plt.scatter(Y_test, predictions, c=colors, cmap='coolwarm')
    plt.plot(
        [Y_test.min(), Y_test.max()],
        [Y_test.min(), Y_test.max()],
        color='red'
    )
    plt.xlabel('Actual Charges')
    plt.ylabel('Predicted Charges')
    plt.title('Predicted vs Actual Insurance Charges (colored by smoker status)')

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_bmi_vs_charges_by_smoker(df, save_path=None):
    """
    Shows the interaction effect: bmi vs charges, split by smoker status.
    Two different slopes = visual proof linear regression struggles here.
    """
    import seaborn as sns
    plt.figure()
    sns.scatterplot(data=df, x='bmi', y='charges', hue='smoker')
    plt.title('BMI vs Charges by Smoker Status')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    import joblib
    from data_loader import load_data
    from sklearn.model_selection import train_test_split

    df = load_data("../data/insurance.csv")
    X = df.iloc[:, :-1]
    Y = df.iloc[:, -1]
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    model = joblib.load("../models/model.pkl")
    preprocessor = joblib.load("../models/preprocessor.pkl")

    X_test_processed = preprocessor.transform(X_test)
    predictions = model.predict(X_test_processed)

    metrics = compute_metrics(Y_test, predictions)
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"R2: {metrics['r2']:.4f}")

    plot_predicted_vs_actual(Y_test, predictions, X_test, save_path="predicted_vs_actual.png")
    plot_bmi_vs_charges_by_smoker(df, save_path="bmi_vs_charges_by_smoker.png")
    print("Plots saved.")
