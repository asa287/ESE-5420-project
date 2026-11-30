"""Build publication figures/tables from saved results; performs no model scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_feedback_analysis as b
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER = b.ROOT / "paper"
IMAGES = PAPER / "images"
IMAGES.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 240, "font.family": "DejaVu Sans"})
colors = ["#237895", "#a7cdd8", "#c97029", "#efc6a8"]
names = ["Lasso min", "Lasso 1-SE", "EN min", "EN 1-SE"]
result = json.loads((b.OUT / "final_holdout_results.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tables-only", action="store_true", help="Update tables and uncertainty summaries from saved results.")
args = parser.parse_args()
if not args.tables_only:
    freq = pd.read_csv(b.OUT / "selection_frequencies_200.csv").pivot(index="feature", columns="setting", values="selection_frequency")
    order = freq[["lasso_1se", "elastic_net_1se"]].mean(axis=1).sort_values(ascending=False, kind="stable").index
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 6.1), sharey=True, gridspec_kw={"wspace": .20})
    for ax, rule, title in zip(axes, ["min", "1se"], ["Minimum CV MAE", "Sparser 1-SE"]):
        values = freq.loc[order, ["lasso_"+rule, "elastic_net_"+rule]].to_numpy()
        im = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1], ["Lasso", "Elastic net"])
        ax.xaxis.tick_top()
        ax.set_title(title, pad=24, fontsize=10)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order, fontsize=7)
        ax.tick_params(axis="y", length=0)
        for i in range(len(order)):
            for j in range(2):
                ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center", fontsize=6.8,
                        color="white" if values[i,j]>.6 else "#182c3b")
    fig.subplots_adjust(left=.40, right=.91, top=.90, bottom=.04)
    bar = fig.colorbar(im, cax=fig.add_axes([.94,.1,.018,.72]))
    bar.set_label("Selection frequency (200 paired refits)", fontsize=8)
    fig.savefig(IMAGES / "selection_frequencies.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(6.8,2.7),gridspec_kw={"wspace":.42})
    j = pd.read_csv(b.OUT / "native_support_jaccard.csv")
    parts = axes[0].violinplot([j.loc[j.setting==k,"jaccard"].to_numpy() for k in b.LABELS], showmeans=True, showextrema=False)
    for body,c in zip(parts["bodies"],colors): body.set_facecolor(c); body.set_alpha(.85)
    axes[0].set_xticks(np.arange(1,5),names,rotation=25,ha="right",fontsize=8)
    axes[0].set_ylabel("Native-support Jaccard")
    axes[0].set_ylim(0,1.02)
    axes[0].set_title("(a) Dependent refit-pair overlaps",fontsize=9)
    for i,k in enumerate(b.LABELS):
        score = result["scores"][k]
        lo,hi = score["mae_ci95"]
        axes[1].errorbar(i,score["mae"],yerr=[[score["mae"]-lo],[hi-score["mae"]]],fmt="o",color=colors[i],capsize=3)
    axes[1].axhline(result["scores"]["training_median"]["mae"],color=".4",ls="--",lw=1,label="Training median")
    axes[1].set_xticks(np.arange(4),names,rotation=25,ha="right",fontsize=8)
    axes[1].set_ylabel("Final MAE: log(1 + shares)")
    axes[1].set_title("(b) Single released final holdout",fontsize=9)
    axes[1].legend(frameon=False,fontsize=7,loc="upper left")
    fig.subplots_adjust(bottom=.26,top=.89,left=.09,right=.99)
    fig.savefig(IMAGES / "stability_prediction.png",bbox_inches="tight")
    plt.close(fig)

    s = pd.read_csv(b.OUT / "simulation_summary.csv")
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.45),sharex=True)
    for ax,metric,title in zip(axes,["precision","recall"],["(a) True-support precision","(b) True-support recall"]):
        for i,key in enumerate(b.LABELS):
            g=s[s.setting==key].sort_values("rho")
            x=g.rho.to_numpy()+(i-1.5)*.012
            y=g[metric].to_numpy()
            ax.errorbar(x,y,yerr=[y-g[metric+"_lo"],g[metric+"_hi"]-y],color=colors[i],marker="o",markersize=3,
                        ls="--" if "1se" in key else "-",capsize=2,label=names[i])
        ax.set_title(title,fontsize=9);ax.set_xlabel("Signal-distractor correlation");ax.set_xticks([0,.5,.9]);ax.set_ylim(.1,1.05)
    axes[1].set_ylim(.90,1.01)
    axes[0].set_ylabel("Mean across 30 datasets")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=8)
    fig.subplots_adjust(bottom=.30,top=.88,wspace=.25)
    fig.savefig(IMAGES / "simulation_precision_recall.png",bbox_inches="tight")
    plt.close(fig)

# Additional uncertainty summaries reuse saved refits and final losses.
# They condition on the original training dataset, fixed penalties and fitted
# predictive models. No estimator is fitted and no prediction is rescored.
refits = np.load(b.OUT / "paired_refits.npz")
selected = np.abs(refits["coefficients"]) > b.THRESHOLD
n_refits = len(selected)
assert selected.shape == (200, 4, 44)
assert refits["labels"].tolist() == b.LABELS


def corrected_stability(frequencies):
    mean_fraction = frequencies.mean(axis=-1)
    indicator_variance = frequencies * (1 - frequencies) * n_refits / (n_refits - 1)
    return 1 - indicator_variance.mean(axis=-1) / (mean_fraction * (1 - mean_fraction))


# Resample an entire paired refit row, keeping all four methods/settings together.
# These intervals quantify finite-refit Monte Carlo estimation uncertainty.
rng = np.random.default_rng(30545)
weights = rng.multinomial(n_refits, np.full(n_refits, 1 / n_refits), size=2000)
frequencies = np.einsum("db,bmf->dmf", weights, selected.astype(float), optimize=True) / n_refits
phi_draws = corrected_stability(frequencies)
phi_point = corrected_stability(selected.mean(axis=0))
phi_intervals = np.quantile(phi_draws, [.025, .975], axis=0).T

saved_losses = np.load(b.OUT / "final_holdout_losses.npz")
losses = saved_losses["losses"]
days = saved_losses["days"]
labels = saved_losses["labels"].tolist()
assert losses.shape == (9112, 6)
lookup = {day: np.flatnonzero(days == day) for day in range(days.min(), days.max() + 1)}
rng = np.random.default_rng(544)
rmse_draws = np.empty((2000, len(labels)))
squared_errors = losses ** 2
for draw in range(len(rmse_draws)):
    rows = b.rows_for_days(b.moving_days(days, rng), lookup)
    rmse_draws[draw] = np.sqrt(squared_errors[rows].mean(axis=0))
rmse_intervals = np.quantile(rmse_draws, [.025, .975], axis=0).T

dev = json.loads((b.OUT / "development_results.json").read_text())
summary = {
    "scope": "Post-release summaries computed only from saved coefficient refits and held-out losses.",
    "phi_interval": "2,000 paired refit-row bootstrap draws, seed 30545. Finite-refit Monte Carlo uncertainty conditional on the original training dataset and fixed penalties.",
    "rmse_interval": "2,000 seven-day moving-block draws, seed 544, matching the MAE sampling scheme. Conditional on fitted predictive models.",
    "input_sha256": {name: hashlib.sha256((b.OUT / name).read_bytes()).hexdigest()
                     for name in ["paired_refits.npz", "final_holdout_losses.npz"]},
    "settings": {}, "phi_differences": {}, "rmse": {}
}
rows = []
for index, (key, name) in enumerate(zip(b.LABELS, names)):
    stat = dev["support_stability"][key]
    assert np.isclose(phi_point[index], stat["chance_corrected_stability"])
    low, high = phi_intervals[index]
    j_low, _, _, _, j_high = stat["jaccard_quantiles_025_25_50_75_975"]
    summary["settings"][key] = {"phi": float(phi_point[index]), "phi_mc_ci95": [float(low), float(high)],
                               "jaccard_pair_spread95": [j_low, j_high]}
    rows.append(f"{name} & {stat['mean_selected']:.2f} ({stat['min_selected']}--{stat['max_selected']}) "
                f"& {stat['jaccard_mean']:.3f} [{j_low:.3f}, {j_high:.3f}] "
                f"& {phi_point[index]:.3f} [{low:.3f}, {high:.3f}] \\\\")
(PAPER / "support_rows.tex").write_text("\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
for rule in ["min", "1se"]:
    en = b.LABELS.index("elastic_net_" + rule)
    lasso = b.LABELS.index("lasso_" + rule)
    summary["phi_differences"][rule] = {
        "en_minus_lasso": float(phi_point[en] - phi_point[lasso]),
        "mc_ci95": np.quantile(phi_draws[:, en] - phi_draws[:, lasso], [.025, .975]).tolist()
    }
rows = []
for label, name in [("training_mean", "Training mean"), ("training_median", "Training median")] + list(zip(b.LABELS, names)):
    score = result["scores"][label]
    low, high = score["mae_ci95"]
    index = labels.index(label)
    rmse_low, rmse_high = rmse_intervals[index]
    assert np.isclose(np.sqrt(squared_errors[:, index].mean()), score["rmse"])
    summary["rmse"][label] = {"point": score["rmse"], "ci95": [float(rmse_low), float(rmse_high)]}
    rows.append(f"{name} & {score['mae']:.4f} [{low:.4f}, {high:.4f}] "
                f"& {score['rmse']:.4f} [{rmse_low:.4f}, {rmse_high:.4f}] \\\\")
(PAPER / "prediction_rows.tex").write_text("\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
(PAPER / "uncertainty_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
groups=pd.read_csv(b.ROOT / "completion_results/group_stability.csv")
rows=[]
for key,name in zip(b.LABELS,names):
    q=groups[groups.setting==key].iloc[0]
    rows.append(f"{name} & {q.observed_group_jaccard:.3f} & {q.size_preserving_null_mean_jaccard:.3f} & {q.null_adjusted_jaccard:.3f} \\\\")
(PAPER / "group_rows.tex").write_text("\n".join(rows)+"\n")
rfpath=b.ROOT / "completion_results/forest_checkpoint_results.json"
if rfpath.exists():
    r=json.loads(rfpath.read_text());score=r["scores"]["random_forest"];lo,hi=score["ci95"]
    diff=r["paired_contrasts"]["random_forest - lasso_min"];dl,dh=diff["ci95"]
    (PAPER / "forest_result.tex").write_text(
        f"The selected forest (depth {r['chosen_depth']}, minimum leaf size {r['chosen_min_samples_leaf']}) obtained checkpoint MAE {score['mae']:.4f} "
        f"(95\\% interval [{lo:.4f}, {hi:.4f}]), compared with 0.5955 for minimum-MAE lasso and 0.6313 for the training median. "
        f"Its paired MAE difference from lasso was {diff['difference']:+.4f} [{dl:+.4f}, {dh:+.4f}]. "
        "This exploratory checkpoint comparison cannot establish final-test performance.\n")
print("Paper figures and numeric table fragments generated from saved results.")
