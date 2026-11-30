"""Check saved scientific artifacts without scoring or tuning any model."""
import hashlib
import json
import subprocess
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_feedback_analysis as b

root = b.ROOT
baseline_commit = "09ea83e"
protected = ["run_feedback_analysis.py", "analysis_results/frozen_protocol.json",
    "analysis_results/chosen_parameters.json", "analysis_results/development_results.json",
    "analysis_results/final_evaluation_lock.json", "analysis_results/final_holdout_results.json",
    "analysis_results/final_holdout_losses.npz", "analysis_results/simulation_replicates.csv"]
hashes = {}
for name in protected:
    old = subprocess.run(["git", "show", f"{baseline_commit}:{name}"], cwd=root, check=True, capture_output=True).stdout
    current = (root / name).read_bytes()
    assert old == current, f"Original primary artifact changed: {name}"
    hashes[name] = hashlib.sha256(current).hexdigest()

refits = np.load(b.OUT / "paired_refits.npz")
assert refits["coefficients"].shape == (200, 4, 44)
cv = pd.read_csv(root / "completion_results/forest_cv.csv")
assert len(cv) == 20 and len(cv[["depth", "leaf"]].drop_duplicates()) == 20
best = cv.loc[cv.mean_mae.idxmin()]
forest = json.loads((root / "completion_results/forest_checkpoint_results.json").read_text())
assert best.depth == forest["chosen_depth"] and best.leaf == forest["chosen_min_samples_leaf"]
assert np.isclose(best.mean_mae, forest["cv_mae"])
saved = np.load(root / "completion_results/forest_checkpoint_losses.npz")
assert saved["losses"].shape == (5897, 3)
assert saved["labels"].tolist() == ["random_forest", "training_median", "lasso_min"]
for i, name in enumerate(saved["labels"]):
    assert np.isclose(saved["losses"][:, i].mean(), forest["scores"][name]["mae"], atol=1e-12)
assert not forest["final_holdout_scored"]

features = refits["features"].tolist()
groups = pd.read_csv(root / "completion_results/correlation_groups.csv")
flattened = [f for members in groups.members for f in members.split("; ")]
assert len(groups) == 40 and len(flattened) == 44 and sorted(flattened) == sorted(features)
correlation = pd.read_csv(root / "completion_results/training_spearman_correlations.csv", index_col=0)
frequencies = pd.read_csv(root / "completion_results/group_frequencies.csv")
for _, group in groups.iterrows():
    members = group.members.split("; ")
    assert np.abs(correlation.loc[members, members].to_numpy()).min() >= .8-1e-12
    idx = [features.index(f) for f in members]
    for j, key in enumerate(b.LABELS):
        expected = (np.abs(refits["coefficients"][:, j, idx]) > b.THRESHOLD).any(axis=1).mean()
        actual = frequencies[(frequencies.setting == key) & (frequencies.group == group.group)].selection_frequency.iloc[0]
        assert np.isclose(actual, expected)

notebook = nbformat.read(root / "notebooks" / "completed_project.ipynb", as_version=4)
cells = [c for c in notebook.cells if c.cell_type == "code"]
assert len(cells) == 4 and all(c.execution_count is not None for c in cells)
assert not [o for c in cells for o in c.outputs if o.output_type == "error"]
checks = {"original_primary_artifacts_byte_identical_to": baseline_commit,
    "protected_artifact_sha256": hashes, "final_holdout_rescored": False,
    "primary_refits": 800, "forest_tuning_settings": 20,
    "forest_loss_rows": 5897, "correlation_groups": 40,
    "group_partition_and_frequency_checks": "passed", "executed_overview_code_cells": 4,
    "notebook_cell_errors": 0}
b.dump(root / "completion_results/completion_validation.json", checks)
print(json.dumps({k: v for k, v in checks.items() if k != "protected_artifact_sha256"}, indent=2))
