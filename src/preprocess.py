"""
preprocess.py

Responsible for one thing: defining how raw features get turned
into numbers the model can use (scaling + encoding).
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERIC_FEATURES = ['age', 'bmi', 'children']
CATEGORICAL_FEATURES = ['smoker', 'sex', 'region']


def build_preprocessor() -> ColumnTransformer:
    """
    Build (but do not fit) the preprocessing pipeline.

    - Numeric features get scaled (StandardScaler)
    - Categorical features get one-hot encoded (OneHotEncoder)

    Returns
    -------
    ColumnTransformer
        An unfitted transformer. Call .fit_transform() on training
        data and .transform() on any other data (test/new data).
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERIC_FEATURES),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor
