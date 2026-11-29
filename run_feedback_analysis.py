"""Teacher-feedback experiments; see ANALYSIS_README.txt for the frozen protocol.

Run stages separately: development, simulation, final --score-final, report.
The final stage is one-shot and refuses to score an already released holdout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import time
import warnings
import zipfile
import urllib.request

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis_results"
ALPHAS = np.logspace(-4, 0, 20)
MIXES = [0.2, 0.5, 0.8, 0.95]
RATIOS = ["n_unique_tokens", "n_non_stop_words", "n_non_stop_unique_tokens"]
LABELS = ["lasso_min", "lasso_1se", "elastic_net_min", "elastic_net_1se"]
DISPLAY = ["Lasso / minimum", "Lasso / 1-SE", "Elastic net / minimum", "Elastic net / 1-SE"]
THRESHOLD = 1e-8
MARGIN = 0.01
NREFITS = 200
SIM_REPS = 30
warnings.filterwarnings("error", category=ConvergenceWarning)


def log(message):
    print(datetime.now().strftime("%H:%M:%S"), message, flush=True)


def dump(path, data):
    path = Path(path)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol():
    OUT.mkdir(exist_ok=True)
    config = {
        "version": 1, "seed": 542, "training_resample_seed": 543,
        "checkpoint_bootstrap_seed": 542, "final_bootstrap_seed": 544,
        "n_refits_per_setting": NREFITS, "evaluation_draws": 2000,
        "block_days": 7, "noninferiority_margin_log_mae": MARGIN,
        "margin_rationale": "0.01 absolute log-MAE, about 1.7% of the prior 0.5955 checkpoint MAE; fixed before final scoring. A design choice, not elicited deployment costs.",
        "primary_contrasts": ["elastic_net_min - lasso_min", "elastic_net_1se - lasso_1se"],
        "decision": "For each predeclared contrast, upper endpoint of paired two-sided 95% percentile interval < 0.01 supports the stated one-sided tolerance criterion. This is not symmetric equivalence. No selection of a winning contrast after scoring.",
        "lasso_alpha_grid": ALPHAS.tolist(), "elastic_net_alpha_grid": ALPHAS.tolist(),
        "elastic_net_mixes": MIXES,
        "tuning_budget": "20 lasso configurations and 80 elastic-net configurations, 5 folds each. Expanded EN grid is disclosed, not an equal-search-budget claim.",
        "one_se_rule": "Best mean fold MAE + sample SD of that candidate's five fold MAEs / sqrt(5). Choose largest eligible alpha; for EN hold the minimum-MAE candidate's mixing ratio fixed. Correlated temporal folds make this a heuristic, not an inferential confidence bound.",
        "coeff_threshold": THRESHOLD, "selection": "Native nonzero support, never top-k. Report list sizes, Jaccard distribution and chance-corrected stability. Empty/empty Jaccard is undefined, not 1.",
        "split": "First 483 observed days tuning/refits; next 96 checkpoint; final 145 holdout. Final selected models refit on all 579 development days.",
        "simulation": {"datasets_per_rho": SIM_REPS, "rhos": [0.0, 0.5, 0.9],
                       "n_train": 500, "n_test": 2000, "p": 44,
                       "active": [0, 8, 16, 24, 32], "beta": [2, -1.5, 1, -1, 0.5],
                       "noise_sd": 1, "alpha_grid": np.logspace(-3, 0, 12).tolist(),
                       "mixes": MIXES, "seed_base": 10542,
                       "cv": "5 shuffled folds for independent simulated rows, same folds for both methods; each independent dataset retuned. No simulated time series."},
        "limitations": "Fixed-penalty refits condition on tuning. Block bootstrap does not model all future drift. Selection stability is not causality. Final CIs condition on fitted models.",
    }
    target = OUT / "frozen_protocol.json"
    if target.exists():
        old = json.loads(target.read_text())
        if old["design"] != config:
            raise RuntimeError("Frozen design differs. Do not overwrite or adapt after final scoring.")
    else:
        dump(target, {"frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                      "code_sha256_at_freeze": digest(__file__), "design": config})
    return config


def load_data():
    path = ROOT / "data/online_news_popularity.zip"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip", path)
    assert digest(path) == "dba2ae526f62ccef6f2f8efb53b0268319f4d0d2719bb98d88958cfe31d58a22"
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open("OnlineNewsPopularity/OnlineNewsPopularity.csv"), skipinitialspace=True)
    df = df.sort_values("timedelta", ascending=False, kind="stable").reset_index(drop=True)
    day = -df.timedelta.to_numpy(dtype=int)
    observed = np.unique(day)
    fit = np.flatnonzero(np.isin(day, observed[:-241]))
    check = np.flatnonzero(np.isin(day, observed[-241:-145]))
    test = np.flatnonzero(np.isin(day, observed[-145:]))
    features = [c for c in df if c not in ["url", "timedelta", "shares", "weekday_is_sunday", "is_weekend"] and not c.startswith(("kw_", "self_reference_"))]
    assert (len(df), len(features), len(fit), len(check), len(test)) == (39644, 44, 24635, 5897, 9112)
    return df, day, fit, check, test, features


def xy(df, rows, features):
    part = df.iloc[rows].copy()
    for c in RATIOS:
        part.loc[~part[c].between(0, 1), c] = np.nan
    return part[features].to_numpy(), np.log1p(part.shares.to_numpy())


def prepare(x):
    imp = SimpleImputer(strategy="median")
    scale = StandardScaler()
    z = scale.fit_transform(imp.fit_transform(x))
    return np.asfortranarray(z), imp, scale


def transform(x, imp, scale):
    return np.asfortranarray(scale.transform(imp.transform(x)))


def estimator(alpha, mix):
    cls = Lasso if mix == 1 else ElasticNet
    extra = {} if mix == 1 else {"l1_ratio": mix}
    return cls(alpha=float(alpha), precompute=True, max_iter=100000,
               tol=1e-6, selection="cyclic", **extra)


def tune(x, y, splits, alphas, mixes, verbose=False):
    prepared = []
    for tr, va in splits:
        z, imp, scale = prepare(x[tr])
        prepared.append((z, y[tr], transform(x[va], imp, scale), y[va]))
    rows = []
    for name, ratios in [("lasso", [1.0]), ("elastic_net", mixes)]:
        for ratio in ratios:
            for alpha in alphas:
                maes, sizes = [], []
                for z, target, v, truth in prepared:
                    m = estimator(alpha, ratio).fit(z, target)
                    maes.append(float(np.mean(np.abs(truth - m.predict(v)))))
                    sizes.append(int((np.abs(m.coef_) > THRESHOLD).sum()))
                rows.append({"method": name, "alpha": float(alpha), "l1_ratio": float(ratio),
                             "mean_mae": float(np.mean(maes)), "fold_sd": float(np.std(maes, ddof=1)),
                             "mean_selected": float(np.mean(sizes)),
                             **{f"fold_{i}_mae": m for i, m in enumerate(maes)}})
            if verbose:
                log(f"CV finished {name}, L1 ratio {ratio}")
    table = pd.DataFrame(rows)
    chosen = {}
    for name in ["lasso", "elastic_net"]:
        t = table[table.method == name]
        best = t.loc[t.mean_mae.idxmin()]
        cutoff = float(best.mean_mae + best.fold_sd / np.sqrt(len(splits)))
        eligible = t[(t.l1_ratio == best.l1_ratio) & (t.mean_mae <= cutoff)]
        sparse = eligible.sort_values("alpha").iloc[-1]
        for rule, row in [("min", best), ("1se", sparse)]:
            chosen[f"{name}_{rule}"] = {"method": name, "rule": rule,
                "alpha": float(row.alpha), "l1_ratio": float(row.l1_ratio),
                "cv_mae": float(row.mean_mae), "cv_mean_selected": float(row.mean_selected),
                "one_se_cutoff": cutoff, "one_se_heuristic": float(best.fold_sd / np.sqrt(len(splits)))}
    return table, chosen


def moving_days(day, rng):
    calendar = np.arange(day.min(), day.max() + 1)
    starts = rng.integers(0, len(calendar) - 6, size=int(np.ceil(len(calendar) / 7)))
    return np.concatenate([calendar[s:s+7] for s in starts])[:len(calendar)]


def rows_for_days(sampled_days, row_lookup):
    return np.concatenate([row_lookup[d] for d in sampled_days])


def evaluation(y, predictions, day, seed):
    names = list(predictions)
    losses = np.column_stack([np.abs(y - predictions[k]) for k in names])
    rng = np.random.default_rng(seed)
    lookup = {d: np.flatnonzero(day == d) for d in range(day.min(), day.max() + 1)}
    draws = np.empty((2000, len(names)))
    for b in range(len(draws)):
        idx = rows_for_days(moving_days(day, rng), lookup)
        draws[b] = losses[idx].mean(axis=0)
    scores = {}
    for i, name in enumerate(names):
        scores[name] = {"mae": float(losses[:, i].mean()),
                       "mae_ci95": np.quantile(draws[:, i], [.025, .975]).tolist(),
                       "rmse": float(np.sqrt(np.mean((y - predictions[name])**2)))}
    comparisons = [("elastic_net_min", "lasso_min"), ("elastic_net_1se", "lasso_1se"),
                   ("lasso_1se", "lasso_min"), ("elastic_net_1se", "elastic_net_min"),
                   ("lasso_min", "training_mean"), ("lasso_min", "training_median")]
    contrasts = {}
    for a, b in comparisons:
        i, j = names.index(a), names.index(b)
        interval = np.quantile(draws[:, i] - draws[:, j], [.025, .975]).tolist()
        contrasts[f"{a} - {b}"] = {"difference": float((losses[:, i] - losses[:, j]).mean()),
            "ci95": interval, "margin": MARGIN,
            "upper_below_margin": bool(interval[1] < MARGIN),
            "lower_above_margin": bool(interval[0] > MARGIN)}
    return {"scores": scores, "contrasts": contrasts, "n": len(y), "scale": "natural log(1 + shares)"}, losses


def support_stats(selected):
    sizes = selected.sum(axis=1)
    pairwise, empty_pairs = [], 0
    for i, j in itertools.combinations(range(len(selected)), 2):
        union = np.logical_or(selected[i], selected[j]).sum()
        if union:
            pairwise.append(float(np.logical_and(selected[i], selected[j]).sum() / union))
        else:
            empty_pairs += 1
    rate = selected.mean()
    chance_corrected = None if rate in [0, 1] else float(1 - selected.var(axis=0, ddof=1).mean() / (rate * (1-rate)))
    return {"mean_selected": float(sizes.mean()), "min_selected": int(sizes.min()),
            "max_selected": int(sizes.max()), "empty_refits": int((sizes == 0).sum()),
            "full_refits": int((sizes == selected.shape[1]).sum()),
            "jaccard_mean": float(np.mean(pairwise)) if pairwise else None,
            "jaccard_quantiles_025_25_50_75_975": np.quantile(pairwise, [.025,.25,.5,.75,.975]).tolist() if pairwise else None,
            "undefined_empty_pairs": empty_pairs, "chance_corrected_stability": chance_corrected,
            "pairwise_values_are_dependent": True}, pairwise


def run_development():
    if (OUT / "development_results.json").exists():
        log("Development results already exist; reusing completed run.")
        return
    df, day, fit, check, test, features = load_data()
    x, y = xy(df, fit, features)
    v, truth = xy(df, check, features)
    fit_days = np.unique(day[fit])
    splits = [(np.flatnonzero(np.isin(day[fit], fit_days[tr])),
               np.flatnonzero(np.isin(day[fit], fit_days[va])))
              for tr, va in TimeSeriesSplit(n_splits=5).split(fit_days)]
    assert all(day[fit][a].max() < day[fit][b].min() for a, b in splits)
    log("Tuning lasso and elastic net on the original five temporal folds.")
    cv, params = tune(x, y, splits, ALPHAS, MIXES, verbose=True)
    cv.to_csv(OUT / "cv_feedback.csv", index=False)
    dump(OUT / "chosen_parameters.json", params)
    log("Chosen parameters: " + json.dumps(params))
    z, imp, scale = prepare(x)
    val = transform(v, imp, scale)
    pred = {"training_mean": np.full(len(truth), y.mean()),
            "training_median": np.full(len(truth), np.median(y))}
    for key, p in params.items():
        model = estimator(p["alpha"], p["l1_ratio"]).fit(z, y)
        pred[key] = model.predict(val)
        p["fit_selected"] = int((np.abs(model.coef_) > THRESHOLD).sum())
    scores, _ = evaluation(truth, pred, day[check], 542)
    original = json.loads((ROOT / "results.json").read_text())
    assert abs(scores["scores"]["lasso_min"]["mae"] - original["checkpoint_mae"]) < 2e-5
    assert np.isclose(params["lasso_min"]["alpha"], original["alpha"])
    dump(OUT / "checkpoint_results.json", scores)
    log("Checkpoint MAEs: " + str({k: round(v["mae"], 5) for k,v in scores["scores"].items()}))
    coefficients = np.empty((NREFITS, len(LABELS), len(features)))
    refit_mae = np.empty((NREFITS, len(LABELS)))
    rng = np.random.default_rng(543)
    lookup = {d: np.flatnonzero(day[fit] == d) for d in range(day[fit].min(), day[fit].max()+1)}
    plans = []
    start = time.monotonic()
    for b in range(NREFITS):
        sampled = moving_days(day[fit], rng)
        plans.append(sampled)
        idx = rows_for_days(sampled, lookup)
        z, imp, scale = prepare(x[idx])
        val = transform(v, imp, scale)
        for j, key in enumerate(LABELS):
            p = params[key]
            m = estimator(p["alpha"], p["l1_ratio"]).fit(z, y[idx])
            coefficients[b, j] = m.coef_
            refit_mae[b, j] = np.mean(np.abs(truth - m.predict(val)))
        if (b+1) % 10 == 0:
            np.savez_compressed(OUT / "refits_partial.npz", coefficients=coefficients[:b+1], checkpoint_mae=refit_mae[:b+1])
            log(f"Paired refits {b+1}/{NREFITS}, four models per draw; elapsed {time.monotonic()-start:.1f}s")
    np.savez_compressed(OUT / "paired_refits.npz", coefficients=coefficients, checkpoint_mae=refit_mae,
                        sampled_calendar_days=np.array(plans), features=features, labels=LABELS)
    stats = {}
    frequency = []
    pair_frames = []
    for j, key in enumerate(LABELS):
        sel = np.abs(coefficients[:, j]) > THRESHOLD
        stats[key], values = support_stats(sel)
        pair_frames.extend({"setting": key, "jaccard": value} for value in values)
        for f, freq in zip(features, sel.mean(axis=0)):
            frequency.append({"setting": key, "feature": f, "selection_frequency": float(freq)})
    pd.DataFrame(frequency).to_csv(OUT / "selection_frequencies_200.csv", index=False)
    pd.DataFrame(pair_frames).to_csv(OUT / "native_support_jaccard.csv", index=False)
    rows = []
    for b in range(NREFITS):
        for j,key in enumerate(LABELS):
            rows.append({"resample": b, "setting": key,
                         "selected": int((np.abs(coefficients[b,j])>THRESHOLD).sum()),
                         "checkpoint_mae": float(refit_mae[b,j]),
                         **dict(zip(features, coefficients[b,j].tolist()))})
    pd.DataFrame(rows).to_csv(OUT / "paired_bootstrap_coefficients.csv", index=False)
    result = {"parameters": params, "support_stability": stats, "checkpoint": scores,
              "n_refits": NREFITS, "data_sha256": digest(ROOT / "data/online_news_popularity.zip"),
              "final_test_scored": False, "features": features,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "pandas": pd.__version__, "sklearn": sklearn.__version__},
              "script_sha256": digest(__file__)}
    dump(OUT / "development_results.json", result)
    (OUT / "refits_partial.npz").unlink(missing_ok=True)
    log("Development experiment complete; final holdout has not been evaluated.")


def simulated_data(rng, n, rho):
    x = rng.normal(size=(n,44))
    for j in range(5):
        active = 8*j
        latent = x[:,active].copy()
        x[:,active+1:active+8] = rho*latent[:,None]+np.sqrt(1-rho*rho)*rng.normal(size=(n,7))
    beta = np.zeros(44)
    beta[[0,8,16,24,32]] = [2,-1.5,1,-1,.5]
    y = x@beta + rng.normal(size=n)
    return x, y, beta != 0


def run_simulation():
    if (OUT / "simulation_summary.csv").exists():
        log("Simulation results already exist; reusing completed run.")
        return
    records = []
    start = time.monotonic()
    for ir, rho in enumerate([0., .5, .9]):
        for rep in range(SIM_REPS):
            seed = 10542 + ir*1000 + rep
            rng = np.random.default_rng(seed)
            x,y,support = simulated_data(rng,500,rho)
            xt,yt,_ = simulated_data(rng,2000,rho)
            splits = list(KFold(n_splits=5,shuffle=True,random_state=seed).split(x))
            _, params = tune(x,y,splits,np.logspace(-3,0,12),MIXES)
            z,imp,scale = prepare(x); v = transform(xt,imp,scale)
            for key,p in params.items():
                m = estimator(p["alpha"],p["l1_ratio"]).fit(z,y)
                selected = np.abs(m.coef_)>THRESHOLD
                tp = int((selected & support).sum()); fp = int((selected & ~support).sum())
                records.append({"rho":rho,"replicate":rep,"seed":seed,"setting":key,
                    "alpha":p["alpha"],"l1_ratio":p["l1_ratio"],"tp":tp,"fp":fp,"fn":5-tp,
                    "selected":int(selected.sum()),"precision":tp/max(1,int(selected.sum())),
                    "recall":tp/5,"test_mae":float(np.mean(np.abs(yt-m.predict(v))))})
            if (rep+1)%5==0:
                pd.DataFrame(records).to_csv(OUT / "simulation_partial.csv",index=False)
                log(f"Simulation rho={rho}: {rep+1}/{SIM_REPS} datasets, elapsed {time.monotonic()-start:.1f}s")
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "simulation_replicates.csv",index=False)
    rows=[]; rng=np.random.default_rng(20542)
    for (rho,key),g in frame.groupby(["rho","setting"],sort=False):
        boot = rng.integers(0,len(g),size=(2000,len(g)))
        row={"rho":rho,"setting":key,"datasets":len(g)}
        for metric in ["precision","recall","selected","test_mae"]:
            a=g[metric].to_numpy(); ci=np.quantile(a[boot].mean(axis=1),[.025,.975])
            row.update({metric:float(a.mean()),metric+"_lo":float(ci[0]),metric+"_hi":float(ci[1])})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "simulation_summary.csv",index=False)
    (OUT / "simulation_partial.csv").unlink(missing_ok=True)
    log("Known-truth simulation complete.")


def run_final():
    lock = OUT / "final_evaluation_lock.json"
    if lock.exists():
        raise RuntimeError("Final evaluation already started or completed. Do not rescore. Use stage report to view saved results.")
    dev = json.loads((OUT / "development_results.json").read_text())
    sim = pd.read_csv(OUT / "simulation_replicates.csv")
    assert dev["n_refits"]==200 and len(sim)==3*SIM_REPS*4
    df,day,fit,check,test,features=load_data()
    x,y=xy(df,np.r_[fit,check],features)
    z,imp,scale=prepare(x)
    models={key:estimator(p["alpha"],p["l1_ratio"]).fit(z,y) for key,p in dev["parameters"].items()}
    frozen={"locked_at_utc":datetime.now(timezone.utc).isoformat(),
            "protocol_sha256":digest(OUT / "frozen_protocol.json"),
            "script_sha256":digest(__file__),"chosen_parameters":dev["parameters"],
            "n_refit_development":len(y),"margin":MARGIN,
            "development_results_sha256":digest(OUT / "development_results.json"),
            "simulation_results_sha256":digest(OUT / "simulation_replicates.csv")}
    with lock.open("x") as f:
        json.dump(frozen,f,indent=2)
    # First access to final predictors/targets for evaluation is after the lock.
    xt,yt=xy(df,test,features);v=transform(xt,imp,scale)
    predictions={"training_mean":np.full(len(yt),y.mean()),
                 "training_median":np.full(len(yt),np.median(y))}
    predictions.update({key:model.predict(v) for key,model in models.items()})
    result,losses=evaluation(yt,predictions,day[test],544)
    result.update({"scored_once":True,"model_parameters":dev["parameters"],
                   "frozen_protocol_sha256":frozen["protocol_sha256"],
                   "final_model_selected_counts":{k:int((np.abs(m.coef_)>THRESHOLD).sum()) for k,m in models.items()}})
    dump(OUT / "final_holdout_results.json",result)
    np.savez_compressed(OUT / "final_holdout_losses.npz",losses=losses,days=day[test],labels=list(predictions))
    log("Final holdout scored ONCE; result saved and further scoring blocked.")


def figures_and_report():
    dev=json.loads((OUT / "development_results.json").read_text())
    frequencies=pd.read_csv(OUT / "selection_frequencies_200.csv")
    data=np.load(OUT / "paired_refits.npz")
    coefs=data["coefficients"]; names=data["features"]
    colors=["#247a9c","#d67d2f"]
    fig,axes=plt.subplots(1,2,figsize=(15,13),sharey=False)
    common_order=np.argsort(frequencies.groupby("feature").selection_frequency.mean().reindex(names).to_numpy(),kind="stable")
    for panel,rule in enumerate(["min","1se"]):
        a=frequencies[frequencies.setting==f"lasso_{rule}"].set_index("feature").reindex(names).selection_frequency.to_numpy()
        b=frequencies[frequencies.setting==f"elastic_net_{rule}"].set_index("feature").reindex(names).selection_frequency.to_numpy()
        order=common_order; y=np.arange(len(order))
        axes[panel].barh(y-.19,a[order],height=.36,color=colors[0],label="Lasso")
        axes[panel].barh(y+.19,b[order],height=.36,color=colors[1],label="Elastic net")
        axes[panel].set_yticks(y,names[order],fontsize=7)
        axes[panel].set_xlim(0,1.03);axes[panel].set_xlabel("Native-support selection frequency / 200 paired refits")
        axes[panel].set_title("Minimum-CV-MAE setting" if rule=="min" else "Sparser 1-SE setting")
        axes[panel].legend(loc="lower right");axes[panel].grid(axis="x",alpha=.2)
    # Identical feature ordering in both panels makes comparisons readable.
    for ax in axes: ax.tick_params(labelleft=True)
    fig.suptitle("Feature selection, not top-k ranking: same 200 seven-day block resamples",fontsize=14)
    fig.text(.02,.008,"Source: UCI Online News Popularity, CC BY 4.0. Derived analysis. Frequencies are conditional on fixed penalties; no causal claims.",fontsize=8)
    fig.tight_layout(rect=[0,.022,1,.97]);fig.savefig(OUT / "selection_comparison.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    j=pd.read_csv(OUT / "native_support_jaccard.csv")
    arrays=[j[j.setting==key].jaccard.to_numpy() for key in LABELS]
    axes[0].boxplot(arrays,showfliers=False,labels=DISPLAY)
    axes[0].set_ylabel("Native-support Jaccard overlap")
    axes[0].set_title("Pairwise values are dependent; descriptive distributions")
    axes[1].boxplot([(np.abs(coefs[:,i])>THRESHOLD).sum(axis=1) for i in range(4)],labels=DISPLAY)
    axes[1].set_ylabel("Number of selected predictors (44 available)")
    axes[1].set_title("List sizes must accompany stability comparisons")
    for ax in axes:ax.tick_params(axis="x",rotation=20);ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(OUT / "stability_and_sparsity.png",dpi=180);plt.close(fig)
    sim=pd.read_csv(OUT / "simulation_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for i,key in enumerate(LABELS):
        d=sim[sim.setting==key].sort_values("rho")
        for ax,metric in zip(axes,["precision","recall"]):
            ax.errorbar(d.rho,d[metric],yerr=[d[metric]-d[metric+"_lo"],d[metric+"_hi"]-d[metric]],marker="o",capsize=3,label=DISPLAY[i])
            ax.set_xlabel("Correlation of a signal feature with each distractor")
            ax.set_ylabel("Mean recovery "+metric);ax.set_ylim(-.03,1.06);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Known truth: 5 active / 44 inputs; 30 independent datasets per condition")
    fig.tight_layout();fig.savefig(OUT / "simulation_recovery.png",dpi=180);plt.close(fig)
    final_path=OUT / "final_holdout_results.json"
    evaluation_name="Final holdout" if final_path.exists() else "Development checkpoint"
    ev=json.loads(final_path.read_text()) if final_path.exists() else dev["checkpoint"]
    all_names=LABELS+["training_mean","training_median"]
    vals=[ev["scores"][k]["mae"] for k in all_names]
    intervals=np.array([ev["scores"][k]["mae_ci95"] for k in all_names])
    fig,ax=plt.subplots(figsize=(11,5))
    for i,(v,ci) in enumerate(zip(vals,intervals)):
        ax.vlines(i,ci[0],ci[1],color="#247a9c",linewidth=2);ax.plot(i,v,"o",color="#247a9c")
    ax.set_xticks(range(6),DISPLAY+["Training mean","Training median"],rotation=15)
    ax.set_ylabel("MAE on natural log(1 + shares)");ax.set_title(evaluation_name+": 95% seven-day block-bootstrap intervals")
    ax.grid(axis="y",alpha=.2);fig.tight_layout();fig.savefig(OUT / "prediction_comparison.png",dpi=180);plt.close(fig)
    lines=["ESE 5420: TEACHER-FEEDBACK ANALYSIS", "", "METHOD AND PROVENANCE",
           "Repository baseline preserved. New analysis implements minimum-CV and native-support 1-SE models.",
           "1-SE is a heuristic because temporal folds overlap. EN mixing ratio stays fixed along its selected path.",
           "CV search: 20 lasso vs 80 EN candidates, disclosed expanded EN budget.",
           "200 paired seven-day training-block refits per setting (800 total). No top-k supports.",
           "2000 paired block-bootstrap evaluation draws. Intervals condition on fitted models.",
           "Tolerance margin was fixed at 0.01 log-MAE before final evaluation; one-sided tolerance, not equivalence.",
           "", "CHOSEN PARAMETERS"]
    for k,p in dev["parameters"].items():
        lines.append(f"{k}: alpha={p['alpha']:.8g}, L1 ratio={p['l1_ratio']}, CV MAE={p['cv_mae']:.6f}, 1-SE cutoff={p['one_se_cutoff']:.6f}")
    lines += ["", "DEVELOPMENT CHECKPOINT (5897 ARTICLES)"]
    for k,s in dev["checkpoint"]["scores"].items():lines.append(f"{k}: MAE={s['mae']:.6f}, 95% CI={s['mae_ci95']}, RMSE={s['rmse']:.6f}")
    lines += ["", "NATIVE FEATURE-SELECTION STABILITY"]
    for k,s in dev["support_stability"].items():
        lines.append(f"{k}: selected {s['mean_selected']:.2f} on average (range {s['min_selected']}-{s['max_selected']}), mean Jaccard={s['jaccard_mean']}, chance-corrected stability={s['chance_corrected_stability']}")
    lines += ["Pairwise Jaccards are dependent; the distribution is descriptive, not thousands of independent replications.",
              "High overlap for dense supports can be mechanical; do not interpret without list size and chance correction.",
              "", "KNOWN-TRUTH SIMULATION", sim[["rho","setting","precision","precision_lo","precision_hi","recall","recall_lo","recall_hi","selected"]].to_string(index=False),
              "Simulation intervals resample 30 independent generated datasets per rho, not dependent Jaccard pairs."]
    if final_path.exists():
        lines += ["", "FINAL HOLDOUT (SCORED ONCE; 9112 ARTICLES)"]
        for k,s in ev["scores"].items():lines.append(f"{k}: MAE={s['mae']:.6f}, 95% CI={s['mae_ci95']}, RMSE={s['rmse']:.6f}")
        for k,s in ev["contrasts"].items():
            lines.append(f"{k}: difference={s['difference']:.6f}, paired 95% CI={s['ci95']}, upper < {MARGIN}: {s['upper_below_margin']}")
    else:lines += ["", "FINAL HOLDOUT REMAINS UNSCORED."]
    lines += ["", "LIMITATIONS AND INTERPRETATION",
              "The prior 0.0617 checkpoint improvement over the training mean was modest; the median is a stronger MAE reference.",
              "Stability is conditional on chosen penalties. It does not establish causal relevance or ground truth on news data.",
              "Share exposure time, upstream topic-feature construction, temporal drift and single-site data limit generalization.",
              "The 0.01 margin is a transparent design choice, not a known economic threshold. Both predeclared comparisons are reported.",
              "Do not change grids, margins, thresholds or model choices after the saved final holdout result.",
              "", "SOURCES",
              "Dataset: https://archive.ics.uci.edu/dataset/332/online+news+popularity (CC BY 4.0).",
              "Nogueira, Sechidis and Brown (2018): https://jmlr.org/papers/v18/17-514.html",
              "Original repository: https://github.com/asa287/ESE-5420-project",
              "", "AI USE",
              "Codex wrote and executed the updated analysis. Team members should review the code and outputs before attributing independent verification to themselves."]
    (OUT / "analysis_report.txt").write_text("\n".join(lines)+"\n")
    log("Figures and analysis_report.txt written.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["development","simulation","final","report"],required=True)
    p.add_argument("--score-final",action="store_true")
    a=p.parse_args();protocol()
    with threadpool_limits(limits=1):
        if a.stage=="development":run_development()
        elif a.stage=="simulation":run_simulation()
        elif a.stage=="final":
            if not a.score_final:raise SystemExit("Explicit --score-final is required for a one-shot final evaluation.")
            run_final()
        else:figures_and_report()


if __name__=="__main__":main()
