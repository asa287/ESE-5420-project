"""Post-release exploratory supplements; never score the final holdout.

Uses first-483-day training data, the 96-day checkpoint, and previously saved
coefficient refits. The original final-test protocol and results are immutable.
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.special import comb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

import run_feedback_analysis as base

OUT = base.ROOT / "completion_results"


def freeze():
    OUT.mkdir(exist_ok=True)
    design = {
        "status": "Exploratory supplement specified after the original final-test release. No new final-test evaluation or tuning.",
        "rf_depths": [3, 5, 8, 12, 20], "rf_min_samples_leaf": [5, 20, 50, 100],
        "rf_trees": 80, "rf_max_features": 0.7, "rf_seed": 30542,
        "rf_cv": "20 settings, original five expanding-window whole-day training folds; select minimum equal-fold mean MAE.",
        "rf_importance": "5 checkpoint permutations per feature, fixed fitted forest, seed 30543. Importance is an exploratory ranking, not native variable selection or a causal effect.",
        "forest_resampling_scope": "Use the proposal's fallback: the 200-refit support comparison remains lasso versus elastic net. No forest support-stability or final-test claim.",
        "groups": "Complete linkage on 1 - abs(Spearman correlation), cut at 0.2, first 483 days only; constant-column off-diagonal correlations set to 0. Every within-group pair has abs correlation >= 0.8.",
        "group_support": "Group selected if any member selected in an existing native support; no refitting or feature transformation.",
        "group_size_null": "For each refit keep its exact number k of selected features. Under a uniform k-subset null, group inclusion probability is 1 - C(44-s,k)/C(44,k), where s is group size. Also estimate mean group Jaccard from 100 null ensembles; descriptive, not an inferential CI.",
        "null_seed": 30544,
        "ranking_sensitivity": "Fixed-k absolute-coefficient rankings: k=5,10,20 for dense minimum models; k=5 for sparse 1-SE models. All chosen coefficients must be nonzero. This measures ranking stability, not native-support stability.",
        "checkpoint_interval": "2,000 seven-calendar-day paired moving-block bootstrap draws, seed 542, conditional on fitted models.",
    }
    path = OUT / "exploratory_protocol.json"
    if path.exists():
        assert json.loads(path.read_text())["design"] == design
    else:
        base.dump(path, {"specified_at_utc": datetime.now(timezone.utc).isoformat(), "design": design})
    return design


def avg_jaccard(support):
    a = support.astype(np.int32)
    intersection = a @ a.T
    counts = a.sum(axis=1)
    union = counts[:, None] + counts[None, :] - intersection
    i, j = np.triu_indices(len(a), 1)
    valid = union[i, j] > 0
    return float(np.mean(intersection[i[valid], j[valid]] / union[i[valid], j[valid]]))


def groups_and_rankings():
    df, day, fit, check, test, features = base.load_data()
    x, _ = base.xy(df, fit, features)  # No final-test feature/target extraction.
    imputed = SimpleImputer(strategy="median").fit_transform(x)
    corr = pd.DataFrame(imputed, columns=features).corr(method="spearman").fillna(0).to_numpy()
    np.fill_diagonal(corr, 1)
    distance = np.clip(1 - np.abs(corr), 0, 1)
    clusters = fcluster(linkage(squareform(distance, checks=False), method="complete"), t=.2, criterion="distance")
    members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    assert all(np.abs(corr[np.ix_(g, g)]).min() >= .8-1e-12 for g in members)
    pd.DataFrame(corr, index=features, columns=features).to_csv(OUT / "training_spearman_correlations.csv")
    pd.DataFrame([{"group": i+1, "size": len(g), "members": "; ".join(features[j] for j in g)}
                  for i, g in enumerate(members)]).to_csv(OUT / "correlation_groups.csv", index=False)
    saved = np.load(base.OUT / "paired_refits.npz")
    assert saved["features"].tolist() == features and saved["labels"].tolist() == base.LABELS
    coefficients = saved["coefficients"]
    group_stats, frequencies, ranks = [], [], []
    rng = np.random.default_rng(30544)
    for m, label in enumerate(base.LABELS):
        support = np.abs(coefficients[:, m]) > base.THRESHOLD
        group_support = np.column_stack([support[:, g].any(axis=1) for g in members])
        k = support.sum(axis=1)
        observed_jaccard = avg_jaccard(group_support)
        null_jaccard = []
        for _ in range(100):
            # Each row is an independent uniform subset with its observed size.
            random_rank = rng.random(support.shape).argsort(axis=1).argsort(axis=1)
            null = random_rank < k[:, None]
            null_groups = np.column_stack([null[:, g].any(axis=1) for g in members])
            null_jaccard.append(avg_jaccard(null_groups))
        null_mean = float(np.mean(null_jaccard))
        group_stats.append({"setting": label, "groups": len(members),
            "mean_selected_groups": float(group_support.sum(axis=1).mean()),
            "observed_group_jaccard": observed_jaccard,
            "size_preserving_null_mean_jaccard": null_mean,
            "null_adjusted_jaccard": (observed_jaccard-null_mean)/(1-null_mean) if null_mean < 1 else None})
        for i, g in enumerate(members):
            null_rate = float(np.mean(1 - comb(len(features)-len(g), k)/comb(len(features), k)))
            observed = float(group_support[:, i].mean())
            frequencies.append({"setting": label, "group": i+1, "size": len(g),
                "members": "; ".join(features[j] for j in g), "selection_frequency": observed,
                "uniform_same_size_null_frequency": null_rate, "frequency_above_size_null": observed-null_rate})
        for size in ([5, 10, 20] if label.endswith("_min") else [5]):
            assert support.sum(axis=1).min() >= size
            top = np.argsort(-np.abs(coefficients[:, m]), axis=1, kind="stable")[:, :size]
            chosen = np.zeros_like(support)
            np.put_along_axis(chosen, top, True, axis=1)
            assert np.all(~chosen | support)
            ranks.append({"setting": label, "k": size, "mean_ranking_jaccard": avg_jaccard(chosen),
                "interpretation": "ranking stability only; not native support"})
    pd.DataFrame(group_stats).to_csv(OUT / "group_stability.csv", index=False)
    pd.DataFrame(frequencies).to_csv(OUT / "group_frequencies.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT / "ranking_sensitivity.csv", index=False)
    base.log(f"Correlation supplement: {len(members)} groups; {[len(g) for g in members if len(g)>1]} non-singleton sizes.")


def forest(design):
    if (OUT / "forest_checkpoint_results.json").exists():
        base.log("Reusing completed exploratory forest results.")
        return
    df, day, fit, check, test, features = base.load_data()
    x, y = base.xy(df, fit, features)
    v, truth = base.xy(df, check, features)
    fit_days = np.unique(day[fit])
    prepared = []
    for a, b in TimeSeriesSplit(n_splits=5).split(fit_days):
        tr = np.flatnonzero(np.isin(day[fit], fit_days[a]))
        va = np.flatnonzero(np.isin(day[fit], fit_days[b]))
        assert day[fit][tr].max() < day[fit][va].min()
        imp = SimpleImputer(strategy="median").fit(x[tr])
        prepared.append((imp.transform(x[tr]), y[tr], imp.transform(x[va]), y[va]))
    def model(depth, leaf):
        return RandomForestRegressor(n_estimators=design["rf_trees"], max_depth=int(depth),
            min_samples_leaf=int(leaf), max_features=design["rf_max_features"],
            random_state=design["rf_seed"], n_jobs=2, criterion="squared_error")
    rows = []
    partial = OUT / "forest_cv_partial.csv"
    cached = pd.read_csv(partial).to_dict("records") if partial.exists() else []
    for depth, leaf in itertools.product(design["rf_depths"], design["rf_min_samples_leaf"]):
        old = [r for r in cached if r["depth"] == depth and r["leaf"] == leaf]
        if old:
            rows.append(old[0]); continue
        errors = []
        for tr, target, va, actual in prepared:
            m = model(depth, leaf).fit(tr, target)
            errors.append(float(np.mean(np.abs(actual-m.predict(va)))))
        rows.append({"depth": depth, "leaf": leaf, "mean_mae": float(np.mean(errors)),
                     **{f"fold_{i}_mae": value for i, value in enumerate(errors)}})
        pd.DataFrame(rows).to_csv(partial, index=False)
        base.log(f"Exploratory forest CV {len(rows)}/20: depth={depth}, leaf={leaf}, MAE={np.mean(errors):.5f}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "forest_cv.csv", index=False)
    best = table.loc[table.mean_mae.idxmin()]
    imp = SimpleImputer(strategy="median").fit(x)
    m = model(best.depth, best.leaf).fit(imp.transform(x), y)
    v = imp.transform(v)
    predictions = {"random_forest": m.predict(v), "training_median": np.full(len(truth), np.median(y))}
    z, old_imp, scale = base.prepare(x)
    chosen = json.loads((base.OUT / "chosen_parameters.json").read_text())
    p = chosen["lasso_min"]
    lm = base.estimator(p["alpha"], p["l1_ratio"]).fit(z, y)
    predictions["lasso_min"] = lm.predict(base.transform(base.xy(df, check, features)[0], old_imp, scale))
    names = list(predictions)
    losses = np.column_stack([np.abs(truth-predictions[k]) for k in names])
    rng = np.random.default_rng(542)
    lookup = {d: np.flatnonzero(day[check] == d) for d in range(day[check].min(), day[check].max()+1)}
    draws = np.array([losses[base.rows_for_days(base.moving_days(day[check], rng), lookup)].mean(axis=0) for _ in range(2000)])
    scores = {name: {"mae": float(losses[:, i].mean()), "ci95": np.quantile(draws[:, i], [.025, .975]).tolist()}
              for i, name in enumerate(names)}
    contrasts = {f"random_forest - {name}": {"difference": float((losses[:, 0]-losses[:, j]).mean()),
        "ci95": np.quantile(draws[:, 0]-draws[:, j], [.025, .975]).tolist()} for j, name in enumerate(names) if j}
    assert np.isclose(scores["lasso_min"]["mae"], json.loads((base.OUT / "checkpoint_results.json").read_text())["scores"]["lasso_min"]["mae"], atol=1e-10)
    importance = permutation_importance(m, v, truth, scoring="neg_mean_absolute_error", n_repeats=5,
        random_state=30543, n_jobs=1)
    pd.DataFrame({"feature": features, "mae_increase_mean": importance.importances_mean,
                  "permutation_sd": importance.importances_std}).sort_values("mae_increase_mean", ascending=False).to_csv(OUT / "forest_checkpoint_permutation_importance.csv", index=False)
    np.savez_compressed(OUT / "forest_checkpoint_losses.npz", losses=losses, labels=names, day=day[check])
    base.dump(OUT / "forest_checkpoint_results.json", {"status": design["status"],
        "n_training": len(y), "n_checkpoint": len(truth), "chosen_depth": int(best.depth),
        "chosen_min_samples_leaf": int(best.leaf), "cv_mae": float(best.mean_mae),
        "scores": scores, "paired_contrasts": contrasts, "final_holdout_scored": False,
        "training_ranking_stability_claim": False})
    partial.unlink(missing_ok=True)
    base.log("Exploratory forest completed; final holdout not scored.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["groups", "forest", "all"], default="all", nargs="?")
    args = parser.parse_args()
    final_path = base.OUT / "final_holdout_results.json"
    locked = base.digest(final_path)
    design = freeze()
    with threadpool_limits(limits=1):
        if args.stage in ["groups", "all"]: groups_and_rankings()
        if args.stage in ["forest", "all"]: forest(design)
    assert base.digest(final_path) == locked
    base.dump(OUT / f"{args.stage}_audit.json", {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_results_sha256_unchanged": locked, "final_test_rescored": False,
        "source_sha256": base.digest(__file__)})


if __name__ == "__main__":
    main()
