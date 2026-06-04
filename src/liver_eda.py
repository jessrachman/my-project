import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """
    Reads the liver patient CSV, recodes the target, handles missing values,
    and removes duplicates.
    
    Missing values: 4 missing values were found in 'albumin_globulin_ratio' in the raw data.
    I chose to impute these with the median of the column because:
    1. The number of missing values is very small (< 1% of the dataset).
    2. Clinical data like this can be skewed, and the median is a more robust 
       measure of central tendency than the mean for imputation.
    
    Args:
        csv_path: Path to the CSV file.
        
    Returns:
        pd.DataFrame: The cleaned DataFrame.
    """
    column_names = [
        "age", "sex", "total_bilirubin", "direct_bilirubin", 
        "alkaline_phosphatase", "alamine_aminotransferase", 
        "aspartate_aminotransferase", "total_proteins", 
        "albumin", "albumin_globulin_ratio", "target"
    ]
    # The file has no header
    df = pd.read_csv(csv_path, header=None, names=column_names)
    
    # Report missing values found in raw data
    missing_counts = df.isnull().sum()
    if missing_counts.any():
        print("Missing values detected in raw data:")
        print(missing_counts[missing_counts > 0])
    
    # Handle missing values: Impute median for albumin_globulin_ratio
    median_val = df["albumin_globulin_ratio"].median()
    df["albumin_globulin_ratio"] = df["albumin_globulin_ratio"].fillna(median_val)
    
    # Recode target: 1 -> "disease", 2 -> "control"
    df["target"] = df["target"].replace({1: "disease", 2: "control"})
    
    # Verify no duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"Removing {duplicates} duplicate rows.")
        df = df.drop_duplicates().reset_index(drop=True)
    
    return df

def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates a summary table with mean and std for numeric features grouped by target.
    
    Args:
        df: The DataFrame (usually the cleaned one).
        
    Returns:
        pd.DataFrame: Summary statistics with columns: 
                     feature, mean_disease, mean_control, std_disease, std_control, n_missing.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    summary_list = []
    for col in numeric_cols:
        # Group by target
        stats = df.groupby("target")[col].agg(["mean", "std"])
        
        # Ensure we handle cases where a class might be missing (though unlikely here)
        mean_disease = stats.loc["disease", "mean"] if "disease" in stats.index else np.nan
        std_disease = stats.loc["disease", "std"] if "disease" in stats.index else np.nan
        mean_control = stats.loc["control", "mean"] if "control" in stats.index else np.nan
        std_control = stats.loc["control", "std"] if "control" in stats.index else np.nan
        
        # Count missing in the provided dataframe
        n_missing = df[col].isnull().sum()
        
        summary_list.append({
            "feature": col,
            "mean_disease": mean_disease,
            "mean_control": mean_control,
            "std_disease": std_disease,
            "std_control": std_control,
            "n_missing": n_missing
        })
        
    return pd.DataFrame(summary_list)

def plot_eda(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """
    Saves three EDA plots to the specified directory.
    
    1. class_balance.png: Bar chart of target counts.
    2. histograms.png: Faceted grid of histograms for numeric features, colored by target.
    3. correlation_heatmap.png: Annotated heatmap of numeric features and binary target.
    
    Args:
        df: The cleaned DataFrame.
        out_dir: Directory to save the plots.
        
    Returns:
        list[Path]: Paths to the saved plots.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Set style
    sns.set_theme(style="whitegrid")
    
    # 1. class_balance.png
    plt.figure(figsize=(8, 6))
    counts = df["target"].value_counts()
    counts.plot(kind="bar", color=["salmon", "lightblue"])
    plt.title("Class Balance: Disease vs Control")
    plt.xlabel("Target")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    cb_path = out_dir / "class_balance.png"
    plt.savefig(cb_path)
    plt.close()
    saved_paths.append(cb_path)
    
    # 2. histograms.png - faceted grid
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    n_features = len(numeric_cols)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        # Using matplotlib as requested
        for target_val, color in zip(["disease", "control"], ["red", "blue"]):
            subset = df[df["target"] == target_val][col]
            ax.hist(subset, bins=20, alpha=0.5, label=target_val, color=color)
        ax.set_title(f"Histogram of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.legend()
        
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
        
    plt.tight_layout()
    hist_path = out_dir / "histograms.png"
    plt.savefig(hist_path)
    plt.close()
    saved_paths.append(hist_path)
    
    # 3. correlation_heatmap.png - seaborn
    df_corr = df.copy()
    # Encode target as 1/0 for correlation analysis
    df_corr["target_encoded"] = df_corr["target"].map({"disease": 1, "control": 0})
    numeric_df = df_corr.select_dtypes(include=[np.number])
    
    plt.figure(figsize=(12, 10))
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap (Target: 1=disease, 0=control)")
    hm_path = out_dir / "correlation_heatmap.png"
    plt.savefig(hm_path)
    plt.close()
    saved_paths.append(hm_path)
    
    return saved_paths

if __name__ == "__main__":
    # Internal execution for verification
    CSV_PATH = Path("data/liver_patient.csv")
    OUT_DIR = Path("notebooks/eda")
    
    if CSV_PATH.exists():
        print(f"--- Loading and Cleaning Data ---")
        df_clean = load_and_clean(CSV_PATH)
        print(f"Cleaned data shape: {df_clean.shape}")
        
        # Save cleaned data
        clean_data_path = Path("data/liver_patient_clean.csv")
        df_clean.to_csv(clean_data_path, index=False)
        print(f"Cleaned data saved to: {clean_data_path}")
        
        print(f"\n--- Summary Table ---")
        summary = summary_table(df_clean)
        print(summary.to_string(index=False))
        
        print(f"\n--- Generating Plots ---")
        plot_paths = plot_eda(df_clean, OUT_DIR)
        for p in plot_paths:
            print(f"Saved: {p}")
    else:
        print(f"Error: {CSV_PATH} not found.")
