PROJECT COMPLETION: PROPOSAL AND INSTRUCTOR FEEDBACK
==================================================

Read paper/main.pdf for the English paper and completed_project.ipynb for an
executed overview. Original results remain in analysis_results/. The newly run
exploratory analyses are separate in completion_results/.

Scope and chronology
--------------------
proposal.txt preserves the submitted proposal, including the forest fallback.
The instructor's later feedback takes priority for the primary analysis: use
native support at minimum-error AND sparser 1-SE settings; do not relabel top-k
coefficient ranking as feature selection.

Completed before the single final-test release:
- Five chronological training folds; fold-local imputation and scaling.
- Lasso and elastic-net tuning, plus training-mean and median references.
- 200 paired seven-day training-block refits per setting, 800 models total.
- Native selection frequencies, Jaccard distributions, list sizes, and
  chance-corrected stability at both penalty rules.
- 90 independently simulated datasets with correlated distractors and known
  support; precision, recall, and dataset-bootstrap intervals.
- A frozen 0.01 log-MAE tolerance and BOTH elastic-net-minus-lasso contrasts.
- One final holdout evaluation, paired seven-day bootstrap intervals, RMSE,
  and the MAE cost of sparsity. The final release is locked and not rerun.

Added after the final-test release (explicitly exploratory):
- Training-only correlation groups; group-size-aware null inclusion rates
  and descriptive size-preserving null group-Jaccard comparisons.
- Forest regression: the proposal's 20 depth/leaf configurations, same five
  training folds, followed by checkpoint evaluation and held-out permutation
  importance. No forest score on the final test.
- Matched-k coefficient-ranking overlap, separately labeled as ranking
  stability. Dense minimum models use k=5,10,20; sparse models use k=5.
- Full English NeurIPS-style paper, related work, limitations, code link,
  source/license attribution, AI acknowledgement, and executable overview.

Explicit scope changes (not uncompleted results)
-----------------------------------------------
Three folds became five after feedback. The elastic-net search expanded to
80 settings, so it is not an equal-search-budget comparison. Native support
is primary; forcing matching list sizes would change the estimand. The
proposal allowed dropping forest resampling: the 200-refit stability study
focuses on lasso versus elastic net. The forest is a limited exploratory
prediction/ranking reference; it has no support-stability or final-test claim.
These changes are disclosed in the paper rather than described as the
unchanged original proposal. The new supplementary protocol was specified
after final release and never changes original hyperparameters or decisions.

Reproduce without rescoring the final test
----------------------------------------
Use Python 3.12 with analysis_requirements.txt (including the notebook
dependencies). Original environment versions are recorded
in analysis_results/environment_lock.txt. From the repository root:

    python -m venv .venv
    .venv/bin/python -m pip install -r analysis_requirements.txt
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python run_feedback_analysis.py --stage development
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python run_feedback_analysis.py --stage simulation
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python run_proposal_completion.py all
    .venv/bin/python make_final_assets.py

Completed original stages reuse saved results. Forest tuning also reuses
saved results; to reproduce its expensive fits, in a copy remove only
completion_results/forest_checkpoint_results.json, then rerun the forest
stage. Do not delete or replace the final-evaluation lock. Never run a new
selection, forest, or additional tuning against the released final holdout.

The final figures/tables use saved JSON/CSV/NPZ files, not new test scoring.
To compile the PDF with an installed TeX distribution:

    cd paper
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex

The official neurips_2026.sty and its small support dependencies are included.
No original article text, URL list, or raw source CSV is redistributed.

Review before course submission
-------------------------------
Review the actual results and interpretation, confirm the Canvas group
number if requested by the final assignment, and use the required uploader.
The paper does not invent undocumented independent human verification.
Do not submit the old early draft or the old baseline-only notebook as the
completed paper. Course-specific final submission/video requirements not
provided here still need to be checked against the final assignment page.

Analysis Complete revision (November 30, 2026)
--------------------------------------------
Submit the repository-root draft.pdf for Analysis Complete. It is byte-identical
to paper/main.pdf. Exploratory correlation-group and forest details appear in
Appendix A. Author contributions reflect the team's confirmed roles.

To update only the paper tables and additional uncertainty summaries:

    python make_final_assets.py --tables-only

This uses saved arrays. Phi intervals resample the 200 paired refit rows and
quantify finite-refit Monte Carlo uncertainty conditional on the original
training data and fixed penalties. Jaccard brackets show the central refit-pair
spread. RMSE intervals use the same saved-loss seven-day draws as MAE. The
method, seeds and input checksums are in paper/uncertainty_summary.json.

The LaTeX source supports pdfLaTeX and Tectonic. With Tectonic installed:

    tectonic paper/main.tex

Copy paper/main.pdf to draft.pdf after compilation and visual inspection.
