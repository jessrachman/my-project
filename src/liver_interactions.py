import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
from src.liver_stats import correct_pvalues, run_tests
from src.liver_models import prepare_features

def stratify_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds age_group and sex_group columns to a copy of the DataFrame.
    
    Age groups: young (< 40), middle (40-59), senior (60+).
    """
    df_new = df.copy()
    
    # Bin age
    # bins: [0, 40), [40, 60), [60, inf)
    bins = [0, 40, 60, 150]
    labels = ["young", "middle", "senior"]
    df_new["age_group"] = pd.cut(df_new["age"], bins=bins, labels=labels, right=False)
    
    # Rename sex for clarity
    df_new["sex_group"] = df_new["sex"]
    
    # Verify no NaNs
    if df_new["age_group"].isnull().any():
        # Handle edge cases where age might be 0 or very large
        df_new["age_group"] = df_new["age_group"].astype(str)
        # This shouldn't happen with our bins unless age is outside [0, 150)
    
    return df_new

def biomarker_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes mean and std for all numeric biomarkers grouped by age, sex, and target.
    """
    if "age_group" not in df.columns:
        df = stratify_groups(df)
        
    numeric_cols = [
        "age", "total_bilirubin", "direct_bilirubin", "alkaline_phosphatase",
        "alamine_aminotransferase", "aspartate_aminotransferase", 
        "total_proteins", "albumin", "albumin_globulin_ratio"
    ]
    
    # Group and aggregate
    grouped = df.groupby(["age_group", "sex", "target"], observed=True)[numeric_cols].agg(["mean", "std"])
    
    # Stack to tidy format
    # Reset index to get age_group, sex, target as columns
    tidy = grouped.stack(level=0, future_stack=True).reset_index()
    tidy.columns = ["age_group", "sex", "target", "feature", "mean", "std"]
    
    return tidy

def test_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tests biomarker associations across subgroups (disease patients only).
    """
    if "age_group" not in df.columns:
        df = stratify_groups(df)
        
    disease_df = df[df["target"] == "disease"]
    numeric_cols = [
        "total_bilirubin", "direct_bilirubin", "alkaline_phosphatase",
        "alamine_aminotransferase", "aspartate_aminotransferase", 
        "total_proteins", "albumin", "albumin_globulin_ratio", "age"
    ]
    
    results = []
    
    for col in numeric_cols:
        # 1. By age_group: Kruskal-Wallis across the three age bins
        groups = [disease_df[disease_df["age_group"] == g][col] for g in ["young", "middle", "senior"]]
        # Filter out empty groups if any
        groups = [g for g in groups if len(g) > 0]
        
        if len(groups) > 1:
            age_stat, age_p = stats.kruskal(*groups)
        else:
            age_stat, age_p = np.nan, np.nan
            
        # 2. By sex: Mann-Whitney U between male and female disease patients
        males = disease_df[disease_df["sex"] == "Male"][col]
        females = disease_df[disease_df["sex"] == "Female"][col]
        
        if len(males) > 0 and len(females) > 0:
            sex_stat, sex_p = stats.mannwhitneyu(males, females)
        else:
            sex_stat, sex_p = np.nan, np.nan
            
        results.append({
            "feature": col,
            "age_kruskal_stat": age_stat,
            "age_p_raw": age_p,
            "sex_mw_stat": sex_stat,
            "sex_p_raw": sex_p
        })
        
    res_df = pd.DataFrame(results)
    
    # Apply BH FDR correction separately
    # For Age
    age_res = correct_pvalues(res_df[["age_p_raw"]].rename(columns={"age_p_raw": "p_value"}))
    res_df["age_p_adjusted"] = age_res["p_adjusted"]
    res_df["age_significant"] = age_res["significant"]
    
    # For Sex
    sex_res = correct_pvalues(res_df[["sex_p_raw"]].rename(columns={"sex_p_raw": "p_value"}))
    res_df["sex_p_adjusted"] = sex_res["p_adjusted"]
    res_df["sex_significant"] = sex_res["significant"]
    
    return res_df

def plot_interactions(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """
    Saves four interaction analysis plots.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    if "age_group" not in df.columns:
        df = stratify_groups(df)
        
    disease_df = df[df["target"] == "disease"]
    numeric_cols = [
        "total_bilirubin", "direct_bilirubin", "alkaline_phosphatase",
        "alamine_aminotransferase", "aspartate_aminotransferase", 
        "total_proteins", "albumin", "albumin_globulin_ratio", "age"
    ]
    
    # 1. biomarker_by_age.png
    plt.figure(figsize=(15, 15))
    for i, col in enumerate(numeric_cols):
        plt.subplot(3, 3, i+1)
        sns.boxplot(data=disease_df, x="age_group", y=col, order=["young", "middle", "senior"])
        plt.title(f"{col} by Age Group")
    plt.tight_layout()
    path1 = out_dir / "biomarker_by_age.png"
    plt.savefig(path1)
    plt.close()
    saved_paths.append(path1)
    
    # 2. biomarker_by_sex.png
    plt.figure(figsize=(15, 15))
    for i, col in enumerate(numeric_cols):
        plt.subplot(3, 3, i+1)
        sns.boxplot(data=disease_df, x="sex", y=col)
        plt.title(f"{col} by Sex")
    plt.tight_layout()
    path2 = out_dir / "biomarker_by_sex.png"
    plt.savefig(path2)
    plt.close()
    saved_paths.append(path2)
    
    # 3. interaction_heatmap.png
    stats_df = run_tests(df) # Overall Cohen's d
    inter_results = test_interactions(df)
    
    # Merge for heatmap
    heatmap_data = pd.merge(stats_df[["feature", "cohens_d"]], 
                            inter_results[["feature", "age_significant", "sex_significant"]], 
                            on="feature")
    
    # Pivot for heatmap
    # Biomarkers as rows, Age/Sex as columns
    hm_viz = heatmap_data.set_index("feature")[["cohens_d", "cohens_d"]].copy() 
    hm_viz.columns = ["age_significant", "sex_significant"]
    
    # Significance labels for annotation
    annots = heatmap_data.set_index("feature")[["age_significant", "sex_significant"]]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(hm_viz, annot=annots, cmap="coolwarm", center=0)
    plt.title("Interaction Significance (Value = Population Cohen's d)")
    path3 = out_dir / "interaction_heatmap.png"
    plt.savefig(path3)
    plt.close()
    saved_paths.append(path3)
    
    # 4. subgroup_roc.png
    plt.figure(figsize=(10, 8))
    notes = []
    
    # Only pass columns that prepare_features expects
    expected_cols = [
        "age", "sex", "total_bilirubin", "direct_bilirubin", "alkaline_phosphatase",
        "alamine_aminotransferase", "aspartate_aminotransferase", 
        "total_proteins", "albumin", "albumin_globulin_ratio", "target"
    ]
    
    for sex_val in ["Male", "Female"]:
        sub_df = df[df["sex"] == sex_val][expected_cols]
        if len(sub_df) < 50:
            notes.append(f"{sex_val} subset has only {len(sub_df)} samples.")
        
        # Simple training for the ROC plot
        X, y = prepare_features(sub_df)
        if len(np.unique(y)) > 1:
            model = LogisticRegression(max_iter=1000, random_state=42)
            model.fit(X, y)
            y_prob = model.predict_proba(X)[:, 1]
            fpr, tpr, _ = roc_curve(y, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{sex_val} (AUC = {roc_auc:.2f})")
            
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves by Sex Subgroup")
    plt.legend()
    
    if notes:
        plt.annotate("\n".join(notes), xy=(0.5, -0.15), xycoords="axes fraction", 
                     ha="center", fontsize=9, color="red")
        
    plt.tight_layout()
    path4 = out_dir / "subgroup_roc.png"
    plt.savefig(path4)
    plt.close()
    saved_paths.append(path4)
    
    return saved_paths

# Prevent pytest from collecting this function as a test
test_interactions.__test__ = False

if __name__ == "__main__":
    from src.liver_eda import load_and_clean
    CSV_PATH = Path("data/liver_patient.csv")
    OUT_DIR = Path("notebooks/interactions")
    
    if CSV_PATH.exists():
        df = load_and_clean(CSV_PATH)
        print("--- Testing Interactions ---")
        results = test_interactions(df)
        print(results.to_string(index=False))
        
        print(f"\n--- Generating Interaction Plots in {OUT_DIR} ---")
        plot_interactions(df, OUT_DIR)
