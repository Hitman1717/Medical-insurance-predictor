"""
test_pipeline.py

A handful of sanity checks — not exhaustive, just enough to catch
obvious breakage (wrong shapes, bad data, nonsense predictions).

Run with: pytest tests/
"""

import sys
import os
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import build_preprocessor  # noqa: E402


@pytest.fixture
def sample_df():
    """A tiny fake dataset shaped like the real one, for fast tests."""
    return pd.DataFrame({
        'age': [25, 40, 60, 33],
        'sex': ['male', 'female', 'male', 'female'],
        'bmi': [22.0, 28.5, 33.0, 26.4],
        'children': [0, 2, 1, 0],
        'smoker': ['no', 'yes', 'no', 'no'],
        'region': ['southeast', 'northwest', 'southwest', 'northeast'],
    })


def test_preprocessor_output_shape(sample_df):
    """Preprocessor should produce one row of output per input row."""
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(sample_df)
    assert transformed.shape[0] == len(sample_df)


def test_preprocessor_output_is_numeric(sample_df):
    """After transform, output should be fully numeric (no strings left)."""
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(sample_df)
    # Should be a numeric array — this will raise if it's not
    transformed.astype(float)


def test_preprocessor_handles_unseen_category(sample_df):
    """
    A region not seen during training shouldn't crash the pipeline
    (thanks to handle_unknown='ignore' in OneHotEncoder).
    """
    preprocessor = build_preprocessor()
    preprocessor.fit(sample_df)

    new_row = pd.DataFrame([{
        'age': 45, 'sex': 'male', 'bmi': 24.0,
        'children': 1, 'smoker': 'no', 'region': 'unknown_region'
    }])
    # Should not raise
    preprocessor.transform(new_row)


def test_data_loader_rejects_missing_columns(tmp_path):
    """load_data should fail loudly if required columns are missing."""
    from data_loader import load_data

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("age,sex,bmi\n25,male,22.0\n")

    with pytest.raises(AssertionError):
        load_data(str(bad_csv))
