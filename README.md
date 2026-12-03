# Are News Popularity Predictors Stable Across Resampled Training Data?

**ESE 5420 · Team Deepsick · Samantha, Crystal, and Linglan**

We compare lasso and elastic net on the UCI Online News Popularity dataset to see how consistently they select the same predictors across training resamples and how sparsity affects prediction error.

## Start here

| What you need | Where to find it |
| --- | --- |
| December 4 rehearsal paper | [Read the current paper](paper.pdf) |
| Analysis Complete submission | [Download the submission PDF](draft.pdf). |
| Paper source | [LaTeX manuscript](paper/main.tex), [figures and tables](paper/) |
| Analysis walkthrough | [Executed overview notebook](notebooks/completed_project.ipynb) |
| Analysis Complete summary | [Study design, findings, and submission details](docs/analysis-complete-summary.txt) |
| Reproduction instructions | [Completion and reproduction guide](docs/reproduction-guide.txt) |
| Presentation prep | [Presentation notes](docs/presentation-notes.txt) |

## Findings

- Both elastic-net versus lasso comparisons met the prespecified tolerance of 0.01 log-MAE on the final holdout.
- Elastic net did not consistently improve the stability of selected predictors across training resamples.
- Sparser settings selected fewer predictors and had higher prediction error than the corresponding minimum-error settings.

## Results and code

| Analysis | Saved outputs | Code |
| --- | --- | --- |
| Primary study | [Results table](analysis_results/results_table.csv), [final holdout scores](analysis_results/final_holdout_results.json), [all primary outputs](analysis_results/) | [Analysis script](run_feedback_analysis.py) |
| Exploratory analyses | [Correlation groups, ranking sensitivity, and development-checkpoint forest benchmark](completion_results/) | [Supplement script](run_proposal_completion.py) |
| Paper figures and tables | [Paper assets](paper/) | [Asset generation script](scripts/make_final_assets.py) |

The primary study includes 800 training-block refits and 90 simulated datasets with known predictor support. The final holdout was scored once and is locked. To review the findings, open the executed notebook or read the saved outputs. To run the overview notebook, use Python 3.12 and the [analysis requirements](analysis_requirements.txt) from the repository root. Open the notebook from the repository root or the notebooks folder. The executed notebook includes saved outputs. Rerunning its cells can refresh exploratory result files while keeping the final holdout locked.

## Project history

- [Submitted proposal](docs/history/proposal.txt)
- [Feedback-stage analysis guide](ANALYSIS_README.txt), [results summary](docs/history/feedback-results.txt), and [executed notebook](notebooks/feedback_analysis.ipynb)
- [Original baseline checkpoint and reproduction notes](docs/history/baseline-guide.md) and [baseline figures and results](baseline_results/)
