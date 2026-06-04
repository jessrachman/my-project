import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.liver_eda import load_and_clean, summary_table, plot_eda

@pytest.fixture
def csv_path():
    return Path("data/liver_patient.csv")

@pytest.fixture
def cleaned_df(csv_path):
    return load_and_clean(csv_path)

def test_load_and_clean_target(cleaned_df):
    # load_and_clean returns a DataFrame with no NaN in target column
    assert cleaned_df["target"].isnull().sum() == 0
    # target column has exactly two unique values: "disease", "control"
    unique_targets = cleaned_df["target"].unique()
    assert set(unique_targets) == {"disease", "control"}

def test_summary_table_rows(cleaned_df):
    # summary_table has one row per numeric feature
    # Numeric features: age, total_bilirubin, direct_bilirubin, alkaline_phosphatase,
    # alamine_aminotransferase, aspartate_aminotransferase, total_proteins, 
    # albumin, albumin_globulin_ratio (Total: 9)
    summary = summary_table(cleaned_df)
    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    assert len(summary) == len(numeric_cols)
    assert len(summary) == 9

def test_plot_eda_files(cleaned_df, tmp_path):
    # plot_eda creates exactly 3 PNGs, each > 5 KB
    plot_paths = plot_eda(cleaned_df, tmp_path)
    
    assert len(plot_paths) == 3
    
    expected_files = ["class_balance.png", "histograms.png", "correlation_heatmap.png"]
    for file_name in expected_files:
        p = tmp_path / file_name
        assert p.exists()
        # Check size > 5 KB (5120 bytes)
        assert p.stat().st_size > 5120
