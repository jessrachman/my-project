import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.liver_eda import load_and_clean
from src.liver_interactions import (
    stratify_groups, biomarker_by_group, test_interactions, plot_interactions
)

@pytest.fixture
def cleaned_df():
    return load_and_clean(Path("data/liver_patient.csv"))

def test_stratify_groups_requirements(cleaned_df):
    df_strat = stratify_groups(cleaned_df)
    
    # stratify_groups returns a DataFrame with 2 more columns than input
    assert len(df_strat.columns) == len(cleaned_df.columns) + 2
    assert "age_group" in df_strat.columns
    assert "sex_group" in df_strat.columns
    
    # age_group contains exactly 3 unique values: "young", "middle", "senior"
    assert set(df_strat["age_group"].unique()) == {"young", "middle", "senior"}
    
    # neither age_group nor sex_group contains NaN
    assert df_strat["age_group"].isnull().sum() == 0
    assert df_strat["sex_group"].isnull().sum() == 0

def test_biomarker_by_group_requirements(cleaned_df):
    tidy = biomarker_by_group(cleaned_df)
    
    # biomarker_by_group returns a long-format DataFrame with columns
    # age_group, sex, target, feature, mean, std
    expected_cols = ["age_group", "sex", "target", "feature", "mean", "std"]
    assert all(col in tidy.columns for col in expected_cols)
    
    # feature column in biomarker_by_group has exactly 9 unique values
    assert tidy["feature"].nunique() == 9

def test_test_interactions_requirements(cleaned_df):
    results = test_interactions(cleaned_df)
    
    # test_interactions returns exactly 9 rows, one per biomarker
    assert len(results) == 9
    
    # all expected columns present in test_interactions output
    expected_cols = [
        "feature", "age_kruskal_stat", "age_p_raw", "age_p_adjusted",
        "age_significant", "sex_mw_stat", "sex_p_raw", "sex_p_adjusted",
        "sex_significant"
    ]
    assert all(col in results.columns for col in expected_cols)
    
    # age_significant and sex_significant are boolean dtype
    assert results["age_significant"].dtype == bool
    assert results["sex_significant"].dtype == bool

def test_plot_interactions_requirements(cleaned_df, tmp_path):
    inter_dir = tmp_path / "notebooks" / "interactions"
    inter_dir.mkdir(parents=True)
    
    plot_paths = plot_interactions(cleaned_df, inter_dir)
    
    # plot_interactions creates exactly 4 PNGs in notebooks/interactions/, each > 5 KB
    assert len(plot_paths) == 4
    
    expected_files = [
        "biomarker_by_age.png", "biomarker_by_sex.png", 
        "interaction_heatmap.png", "subgroup_roc.png"
    ]
    for file_name in expected_files:
        p = inter_dir / file_name
        assert p.exists()
        assert p.stat().st_size > 5120
