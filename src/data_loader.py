"""
data_loader.py

Responsible for one thing: getting a clean, validated DataFrame
ready for the rest of the pipeline to use.
"""

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Load the insurance dataset from a CSV file, validate it,
    and apply memory-efficient dtypes.

    Parameters
    ----------
    path : str
        Path to the insurance.csv file.

    Returns
    -------
    pd.DataFrame
        Cleaned, validated dataframe.
    """
    df = pd.read_csv(path)

    # --- validation ---
    expected_cols = {'age', 'sex', 'bmi', 'children', 'smoker', 'region', 'charges'}
    assert expected_cols.issubset(df.columns), "Missing expected columns!"
    assert df['charges'].isnull().sum() == 0, "Dataset has missing values in 'charges'!"
    assert (df['age'] > 0).all(), "Found invalid age values!"

    # --- memory-efficient dtypes ---
    df['age'] = df['age'].astype('int8')
    df['children'] = df['children'].astype('int8')
    df['bmi'] = df['bmi'].astype('float32')
    df['charges'] = df['charges'].astype('float32')

    return df


if __name__ == "__main__":
    df = load_data("../data/insurance.csv")
    print(df.info())
    print(df.head())
