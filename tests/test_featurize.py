import pandas as pd
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.featurize import engineer_features

CURRENT_YEAR = 2024


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Car_Name": ["maruti swift", "honda city"],
        "year": [2018, 2015],
        "km_driven": [45000, 80000],
        "fuel": ["Petrol", "Diesel"],
        "seller_type": ["Individual", "Dealer"],
        "transmission": ["Manual", "Automatic"],
        "owner": ["First Owner", "Second Owner"],
        "selling_price": [500000, 700000],
    })


def test_car_age_derived(sample_df):
    df, _ = engineer_features(sample_df, ["Car_Name", "fuel", "seller_type", "transmission", "owner"])
    assert "car_age" in df.columns
    assert df["car_age"].iloc[0] == CURRENT_YEAR - 2018


def test_year_km_dropped(sample_df):
    df, _ = engineer_features(sample_df, ["Car_Name", "fuel", "seller_type", "transmission", "owner"])
    assert "year" not in df.columns
    assert "km_driven" not in df.columns


def test_encoders_returned(sample_df):
    _, encoders = engineer_features(sample_df, ["fuel", "transmission"])
    assert "fuel" in encoders
    assert "transmission" in encoders


def test_log_km_nonnegative(sample_df):
    df, _ = engineer_features(sample_df, [])
    assert (df["log_km_driven"] >= 0).all()
