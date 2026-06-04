import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.liver_eda import load_and_clean
from src.liver_stats import run_tests, correct_pvalues, plot_stats

@pytest.fixture
def cleaned_df():
    return load_and_clean(Path("data/liver_patient.csv"))

def test_run_tests_requirements(cleaned_df):
    results = run_tests(cleaned_df)
    
    # run_tests returns exactly 9 rows, one per numeric feature
    assert len(results) == 9
    
    # columns feature, test_used, statistic, p_value, cohens_d all present
    expected_cols = ["feature", "test_used", "statistic", "p_value", "cohens_d"]
    assert all(col in results.columns for col in expected_cols)
    
    # test_used values are only "t-test" or "mann-whitney"
    assert results["test_used"].isin(["t-test", "mann-whitney"]).all()
    
    # cohens_d column contains no NaN
    assert results["cohens_d"].isnull().sum() == 0

def test_correct_pvalues_requirements(cleaned_df):
    results = run_tests(cleaned_df)
    results_copy = results.copy()
    corrected = correct_pvalues(results)
    
    # correct_pvalues adds p_adjusted and significant columns
    assert "p_adjusted" in corrected.columns
    assert "significant" in corrected.columns
    
    # significant column is boolean dtype
    assert corrected["significant"].dtype == bool
    
    # correct_pvalues does not mutate its input (check with df.equals)
    assert results.equals(results_copy)

def test_plot_stats_requirements(cleaned_df, tmp_path):
    # Ensure directory exists for the test
    stats_dir = tmp_path / "notebooks" / "stats"
    stats_dir.mkdir(parents=True)
    
    results = run_tests(cleaned_df)
    corrected = correct_pvalues(results)
    plot_paths = plot_stats(corrected, stats_dir)
    
    # plot_stats creates exactly 2 PNGs in notebooks/stats/, each > 5 KB
    assert len(plot_paths) == 2
    
    expected_files = ["effect_sizes.png", "pvalue_comparison.png"]
    for file_name in expected_files:
        p = stats_dir / file_name
        assert p.exists()
        assert p.stat().st_size > 5120
