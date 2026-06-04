import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path

def run_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs statistical comparison between disease and control groups for numeric biomarkers.
    
    Test selection:
    For each feature, the Shapiro-Wilk test (scipy.stats.shapiro) is applied to both 
    disease and control groups. A p-value threshold of 0.05 is used:
    - If p > 0.05 for both groups (normality assumed) -> Two-sample t-test (ttest_ind).
    - Otherwise (non-normal distribution) -> Mann-Whitney U test.
    
    Cohen's d is calculated using the pooled standard deviation formula:
    s_pooled = sqrt(((n1-1)*s1^2 + (n2-1)*s2^2) / (n1+n2-2))
    d = (mean1 - mean2) / s_pooled
    
    Args:
        df: Cleaned DataFrame containing numeric biomarkers and a 'target' column.
        
    Returns:
        pd.DataFrame: Results with columns: feature, test_used, statistic, p_value, cohens_d.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    results = []
    
    disease_df = df[df["target"] == "disease"]
    control_df = df[df["target"] == "control"]
    
    n1 = len(disease_df)
    n2 = len(control_df)
    
    for col in numeric_cols:
        d1 = disease_df[col]
        d2 = control_df[col]
        
        # Normality test
        _, p_shapiro1 = stats.shapiro(d1)
        _, p_shapiro2 = stats.shapiro(d2)
        
        if p_shapiro1 > 0.05 and p_shapiro2 > 0.05:
            test_used = "t-test"
            stat, p_val = stats.ttest_ind(d1, d2)
        else:
            test_used = "mann-whitney"
            stat, p_val = stats.mannwhitneyu(d1, d2)
            
        # Cohen's d (pooled SD)
        m1, m2 = d1.mean(), d2.mean()
        v1, v2 = d1.var(), d2.var()
        
        pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        if pooled_var > 0:
            cohens_d = (m1 - m2) / np.sqrt(pooled_var)
        else:
            cohens_d = 0.0
            
        results.append({
            "feature": col,
            "test_used": test_used,
            "statistic": stat,
            "p_value": p_val,
            "cohens_d": cohens_d
        })
        
    return pd.DataFrame(results)

def correct_pvalues(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies Benjamini-Hochberg FDR correction to p-values.
    Does not mutate the input DataFrame.
    
    Args:
        results_df: DataFrame containing a 'p_value' column.
        
    Returns:
        pd.DataFrame: A copy of the input with added 'p_adjusted' and 'significant' columns.
    """
    df = results_df.copy()
    
    # Apply BH correction
    rejected, p_adj, _, _ = multipletests(df["p_value"], alpha=0.05, method='fdr_bh')
    
    df["p_adjusted"] = p_adj
    df["significant"] = rejected
    
    return df

def plot_stats(results_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """
    Generates and saves statistical plots.
    
    1. effect_sizes.png: Horizontal bar chart of Cohen's d per feature.
    2. pvalue_comparison.png: Scatter plot of raw vs adjusted p-values.
    
    Args:
        results_df: DataFrame with statistical results and FDR correction.
        out_dir: Directory to save the plots.
        
    Returns:
        list[Path]: Paths to the saved plots.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # 1. effect_sizes.png - Seaborn
    plt.figure(figsize=(10, 8))
    # Sort by absolute value of Cohen's d
    plot_df = results_df.copy()
    plot_df["abs_d"] = plot_df["cohens_d"].abs()
    plot_df = plot_df.sort_values("abs_d", ascending=False)
    
    sns.barplot(
        data=plot_df, 
        y="feature", 
        x="cohens_d", 
        hue="significant", 
        palette={True: "salmon", False: "lightgray"},
        dodge=False
    )
    plt.title("Effect Sizes (Cohen's d) by Feature")
    plt.axvline(0, color="black", linestyle="-", linewidth=0.8)
    es_path = out_dir / "effect_sizes.png"
    plt.savefig(es_path)
    plt.close()
    saved_paths.append(es_path)
    
    # 2. pvalue_comparison.png - Matplotlib
    plt.figure(figsize=(8, 8))
    plt.scatter(results_df["p_value"], results_df["p_adjusted"], alpha=0.7, c="blue")
    plt.axhline(0.05, color="red", linestyle="--", label="alpha = 0.05")
    plt.axvline(0.05, color="red", linestyle="--")
    
    plt.title("Raw p-value vs. Benjamini-Hochberg Adjusted p-value")
    plt.xlabel("Raw p-value")
    plt.ylabel("Adjusted p-value")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    
    pv_path = out_dir / "pvalue_comparison.png"
    plt.savefig(pv_path)
    plt.close()
    saved_paths.append(pv_path)
    
    return saved_paths

if __name__ == "__main__":
    from src.liver_eda import load_and_clean
    
    CSV_PATH = Path("data/liver_patient.csv")
    STATS_OUT_DIR = Path("notebooks/stats")
    
    if CSV_PATH.exists():
        print("--- Running Statistical Analysis ---")
        df = load_and_clean(CSV_PATH)
        
        results = run_tests(df)
        results = correct_pvalues(results)
        
        print("\nStatistical Results:")
        print(results.to_string(index=False))
        
        print(f"\n--- Generating Plots in {STATS_OUT_DIR} ---")
        paths = plot_stats(results, STATS_OUT_DIR)
        for p in paths:
            print(f"Saved: {p}")
    else:
        print(f"Error: {CSV_PATH} not found.")
