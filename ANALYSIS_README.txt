TEACHER-FEEDBACK EXPERIMENTS

Use Python 3.12. Install analysis_requirements.txt in an isolated environment.
The original checkpoint is documented in docs/history/baseline-guide.md, with
baseline.ipynb at the repository root and the runner in scripts/run_baseline.py.
New results live in analysis_results/. Do not mix old and new protocols.

Reproduce on a NEW copy without pre-existing analysis_results:
  python -m pip install -r analysis_requirements.txt
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_feedback_analysis.py --stage development
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_feedback_analysis.py --stage simulation

These stages do not score the final holdout. Inspect development results, verify
the complete simulation, and review the frozen protocol before final evaluation.
For a deliberately authorized one-shot final evaluation:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_feedback_analysis.py --stage final --score-final
  python run_feedback_analysis.py --stage report

The delivered analysis_results already contains the executed experiments. Read
saved final_holdout_results.json. Do not delete the lock, alter the experiment,
or rescore the final holdout to search for a better model. The report stage can
be rerun without fitting or scoring anything.

Main design:
- Same 44 features, chronological split and five whole-day CV folds as baseline.
- Lasso: 20 alphas. Elastic net: the same 20 alphas x four mixing ratios.
  This expands the original proposed EN tuning budget; both grids and this
  departure are explicitly recorded. No equal-search-budget claim is made.
- Minimum-MAE and 1-SE settings for BOTH methods. For elastic net, fix the
  mixing ratio at its minimum-CV-MAE choice, then take the largest alpha whose
  CV MAE is within best-fold SD/sqrt(5) of the minimum. Temporal folds are
  dependent, so 1-SE is a model-selection heuristic, not a confidence bound.
- 200 IDENTICAL seven-calendar-day block samples across all four settings.
  Imputation/scaling are re-fitted on every sample. Penalties are fixed during
  refits. Native nonzero coefficients define the support; never take top k.
- Report selection frequencies, list sizes, descriptive Jaccard distributions
  and the Nogueira chance-corrected stability measure. Dependent pairs are not
  treated as independent replications. Empty/empty Jaccard is left undefined.
- Add the training median (on log target) alongside the training mean.
- Prespecify delta=0.01 log-MAE, before scoring the final set. This is about
  1.7% of the earlier 0.5955 checkpoint MAE, not a known business-cost margin.
  Upper bound < delta supports the specified one-sided tolerance criterion;
  it does not establish symmetric equivalence. Report both predeclared
  contrasts, without choosing one after seeing final scores.
- Known-truth simulation: n=500 training and 2000 fresh test samples, p=44,
  5 active features with beta=(2,-1.5,1,-1,0.5), independent Gaussian noise SD=1.
  Seven distractors share correlation rho with each signal feature. rho is
  0, 0.5 or 0.9. Four extra inputs are independent noise. Each rho has 30
  independent datasets. Tune models separately per dataset with common 5-fold
  shuffled splits (these simulated observations are independent, not temporal).
  Report precision/recall and intervals over independent generated datasets.

Files of interest:
  frozen_protocol.json: rules recorded before full experiments.
  cv_feedback.csv: every candidate and its five validation errors.
  development_results.json: settings, checkpoint scores and support stability.
  paired_refits.npz: all 800 coefficient vectors and the sampled calendar days.
  selection_frequencies_200.csv: native-support frequencies for both methods.
  simulation_replicates.csv: individual simulation datasets and recovery scores.
  simulation_summary.csv: mean recovery and 95% intervals.
  final_evaluation_lock.json: rules/parameters/results hashes frozen before final scoring.
  final_holdout_results.json: one-shot final scores and paired intervals.
  analysis_report.txt and PNG figures: summaries for the paper.

Limitations: upstream topic features, uneven share exposure time, temporal drift,
fixed-penalty conditioning and the single website remain limitations. Stability
is not causality. The simulation is the only part with a known true support.

Sources:
https://archive.ics.uci.edu/dataset/332/online+news+popularity (CC BY 4.0)
https://scikit-learn.org/stable/modules/linear_model.html
https://jmlr.org/papers/v18/17-514.html

AI use: Codex implemented and ran these experiments. Group members should review
the implementation and results themselves before stating independent verification.
