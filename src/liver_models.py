import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score, 
    recall_score, confusion_matrix, roc_curve, auc
)

def prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepares features for modeling: one-hot encoding, scaling, and target mapping.
    
    Pedagogical Note on Scaling:
    In this implementation, StandardScaler is fitted on the full dataset before splitting.
    This is done for simplicity in this specific task. However, in a real-world or 
    production setting, this constitutes 'Data Leakage'. By fitting on the entire 
    dataset, the scaler 'sees' the distribution of the future test data, which can 
    lead to overly optimistic performance evaluations.
    
    Production Risk: The model may fail to generalize to truly unseen data because its 
    input features were standardized using information that wouldn't be available at inference time.
    
    Args:
        df: Cleaned DataFrame from load_and_clean.
        
    Returns:
        tuple[np.ndarray, np.ndarray]: (X, y) where X is scaled features and y is binary target.
    """
    # 1. One-hot encode sex (drop_first=True)
    # Assuming 'sex' column contains 'Male'/'Female' or similar
    df_encoded = pd.get_dummies(df, columns=["sex"], drop_first=True)
    
    # 2. Map target to binary: disease=1, control=0
    y = df_encoded["target"].map({"disease": 1, "control": 0}).values
    X_raw = df_encoded.drop("target", axis=1)
    
    # 3. Scale all numeric features with StandardScaler
    # Fitting on the full dataset as requested (noting the leakage caveat)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # Store feature names globally or in a way we can retrieve for plotting later
    # Since we must return np.ndarray, we'll recreate names in plot_models based on column order
    return X_scaled, y

def split_and_train(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> dict:
    """
    Performs a stratified split and trains Logistic Regression and KNN.
    
    Args:
        X: Scaled features.
        y: Binary target.
        random_state: Seed for reproducibility.
        
    Returns:
        dict: Contains X_train, X_test, y_train, y_test, lr_model, knn_model.
    """
    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    
    # Verify class balance is preserved within +/- 2% of original ratio
    orig_ratio = np.mean(y)
    train_ratio = np.mean(y_train)
    test_ratio = np.mean(y_test)
    
    if abs(train_ratio - orig_ratio) > 0.02 or abs(test_ratio - orig_ratio) > 0.02:
        print(f"Warning: Stratification drift detected. Orig: {orig_ratio:.4f}, Train: {train_ratio:.4f}, Test: {test_ratio:.4f}")
    
    # LogisticRegression
    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    lr.fit(X_train, y_train)
    
    # KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "lr_model": lr,
        "knn_model": knn
    }

def evaluate_models(split_dict: dict) -> pd.DataFrame:
    """
    Evaluates models on the test set using various metrics.
    
    Args:
        split_dict: Dictionary from split_and_train.
        
    Returns:
        pd.DataFrame: Evaluation metrics for both models.
    """
    X_test = split_dict["X_test"]
    y_test = split_dict["y_test"]
    models = {
        "Logistic Regression": split_dict["lr_model"],
        "K-Nearest Neighbors": split_dict["knn_model"]
    }
    
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred, average="weighted"),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "precision": precision_score(y_test, y_pred, average="weighted"),
            "recall": recall_score(y_test, y_pred, average="weighted")
        })
        
    return pd.DataFrame(results)

def plot_models(split_dict: dict, out_dir: Path) -> list[Path]:
    """
    Saves confusion matrices, ROC curves, and feature importance plots.
    
    Args:
        split_dict: Dictionary from split_and_train.
        out_dir: Directory to save plots.
        
    Returns:
        list[Path]: Paths to the saved plots.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    X_test = split_dict["X_test"]
    y_test = split_dict["y_test"]
    lr_model = split_dict["lr_model"]
    knn_model = split_dict["knn_model"]
    
    # 1. confusion_matrices.png - Seaborn
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for i, (name, model) in enumerate([("Logistic Regression", lr_model), ("K-Nearest Neighbors", knn_model)]):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Calculate percentages
        cm_perc = cm.astype('float') / cm.sum() * 100
        # Format annotations: "Count\n(Percent%)"
        labels = [f"{count}\n({perc:.1f}%)" for count, perc in zip(cm.flatten(), cm_perc.flatten())]
        labels = np.asarray(labels).reshape(2, 2)
        
        sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", ax=axes[i], 
                    xticklabels=["Control", "Disease"], yticklabels=["Control", "Disease"])
        axes[i].set_title(f"Confusion Matrix: {name}")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
        
    cm_path = out_dir / "confusion_matrices.png"
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()
    saved_paths.append(cm_path)
    
    # 2. roc_curves.png - Matplotlib
    plt.figure(figsize=(10, 8))
    for name, model in [("Logistic Regression", lr_model), ("K-Nearest Neighbors", knn_model)]:
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.2f})")
        
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    roc_path = out_dir / "roc_curves.png"
    plt.savefig(roc_path)
    plt.close()
    saved_paths.append(roc_path)
    
    # 3. feature_importance.png - LR Only, Matplotlib
    # We need feature names. In prepare_features we encoded sex and dropped first.
    # Feature order: age, sex_Male (assuming), total_bilirubin, ...
    # Let's dynamically get names if possible, or use a hardcoded list based on T1/T2 knowledge.
    feature_names = [
        "age", "total_bilirubin", "direct_bilirubin", 
        "alkaline_phosphatase", "alamine_aminotransferase", 
        "aspartate_aminotransferase", "total_proteins", 
        "albumin", "albumin_globulin_ratio", "sex_Male"
    ]
    
    coefs = lr_model.coef_[0]
    imp_df = pd.DataFrame({"feature": feature_names, "importance": np.abs(coefs)})
    imp_df = imp_df.sort_values("importance", ascending=True) # Ascending for horizontal bar
    
    plt.figure(figsize=(10, 8))
    plt.barh(imp_df["feature"], imp_df["importance"], color="teal")
    plt.title("Standardized Coefficients (Absolute Values) - Logistic Regression")
    plt.xlabel("Absolute Coefficient Value")
    plt.ylabel("Feature")
    plt.annotate("Note: KNN does not provide native feature importances.", 
                 xy=(0.5, -0.1), xycoords="axes fraction", ha="center", fontsize=10, color="gray")
    
    fi_path = out_dir / "feature_importance.png"
    plt.tight_layout()
    plt.savefig(fi_path)
    plt.close()
    saved_paths.append(fi_path)
    
    return saved_paths

if __name__ == "__main__":
    from src.liver_eda import load_and_clean
    
    CSV_PATH = Path("data/liver_patient.csv")
    MODEL_OUT_DIR = Path("notebooks/models")
    
    if CSV_PATH.exists():
        print("--- Preparing Data ---")
        df = load_and_clean(CSV_PATH)
        X, y = prepare_features(df)
        
        print("\n--- Training Models ---")
        split_dict = split_and_train(X, y)
        
        print("\n--- Evaluating Models ---")
        eval_df = evaluate_models(split_dict)
        print(eval_df.to_string(index=False))
        
        print(f"\n--- Generating Plots in {MODEL_OUT_DIR} ---")
        paths = plot_models(split_dict, MODEL_OUT_DIR)
        for p in paths:
            print(f"Saved: {p}")
    else:
        print(f"Error: {CSV_PATH} not found.")
