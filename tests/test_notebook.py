import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import json
from pathlib import Path
import pytest

def test_notebook_validity():
    nb_path = Path("notebooks/liver_analysis.ipynb")
    assert nb_path.exists()
    
    # Valid JSON
    with open(nb_path, 'r') as f:
        nb_data = json.load(f)
    
    # nbformat read (nbformat >= 4.5 is the latest version common)
    nb = nbformat.reads(json.dumps(nb_data), as_version=4)
    assert nb.nbformat >= 4
    
    # Total cell count >= 30
    assert len(nb.cells) >= 30
    
    # No cell contains "TODO" or "placeholder"
    nb_str = json.dumps(nb_data).lower()
    assert "todo" not in nb_str
    assert "placeholder" not in nb_str
    
    # At least 5 H2 markdown headings
    h2_count = 0
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            source = "".join(cell.source)
            # Check for H2 headings at the start of a line
            if "## " in source:
                h2_count += source.count("## ")
    assert h2_count >= 5

def test_notebook_execution():
    nb_path = Path("notebooks/liver_analysis.ipynb")
    with open(nb_path) as f:
        nb = nbformat.read(f, as_version=4)
    
    # Execute the notebook
    ep = ExecutePreprocessor(timeout=120, kernel_name='python3')
    # resources metadata path ensures it runs from within 'notebooks/'
    ep.preprocess(nb, {'metadata': {'path': 'notebooks/'}})
    
    # Verify all 12 expected PNGs exist in their respective notebooks/ subdirectories
    expected_pngs = [
        "notebooks/eda/class_balance.png",
        "notebooks/eda/histograms.png",
        "notebooks/eda/correlation_heatmap.png",
        "notebooks/stats/effect_sizes.png",
        "notebooks/stats/pvalue_comparison.png",
        "notebooks/models/confusion_matrices.png",
        "notebooks/models/roc_curves.png",
        "notebooks/models/feature_importance.png",
        "notebooks/interactions/biomarker_by_age.png",
        "notebooks/interactions/biomarker_by_sex.png",
        "notebooks/interactions/interaction_heatmap.png",
        "notebooks/interactions/subgroup_roc.png"
    ]
    
    for png in expected_pngs:
        assert Path(png).exists(), f"Expected plot {png} was not generated or is missing."
