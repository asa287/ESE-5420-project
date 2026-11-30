"""Build an executable notebook that reuses the completed, auditable experiments."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.cells = [
    nbf.v4.new_markdown_cell("""# News popularity: analysis after draft feedback

This notebook displays results actually produced by `run_feedback_analysis.py`.
The minimum-CV and 1-SE variants of lasso and elastic net each have 200 paired
training refits. The simulation has 30 independent datasets at each of three
correlations. Original baseline files are preserved.

Install [the analysis requirements](../analysis_requirements.txt) and open this notebook from the repository root or notebooks folder.
The delivered results include the one-shot final evaluation. Do not retune or
rescore that holdout. Missing development/simulation outputs can be generated
below; final evaluation always requires the separate explicit CLI flag documented
in [the analysis guide](../ANALYSIS_README.txt)."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import json
import sys
import pandas as pd
from IPython.display import display, Image
from threadpoolctl import threadpool_limits
ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
assert (ROOT / 'run_feedback_analysis.py').is_file()
sys.path.insert(0, str(ROOT))

import run_feedback_analysis as study
OUT = ROOT / 'analysis_results'
study.protocol()
with threadpool_limits(limits=1):
    study.run_development()
    study.run_simulation()
    study.figures_and_report()
dev = json.loads((OUT / 'development_results.json').read_text())
print('Paired training draws per setting:', dev['n_refits'])
print('Coefficient tensor shape: 200 x 4 x 44')
print('Final results already saved:', (OUT / 'final_holdout_results.json').exists())"""),
    nbf.v4.new_markdown_cell("""## Frozen settings and sparse selection

The 1-SE variant uses the largest eligible alpha on the chosen mixing-ratio path.
Its cutoff is minimum mean fold MAE plus fold SD / sqrt(5). With overlapping temporal
folds this is a selection heuristic, not an inferential standard error.
Native support means |standardized coefficient| > 1e-8, never the top k ranks.
The expanded tuning grid (20 lasso versus 80 elastic-net candidates) is disclosed."""),
    nbf.v4.new_code_cell("""display(pd.DataFrame(dev['parameters']).T[
    ['alpha', 'l1_ratio', 'cv_mae', 'one_se_cutoff', 'fit_selected']])
display(pd.DataFrame(dev['support_stability']).T[
    ['mean_selected', 'min_selected', 'max_selected', 'jaccard_mean',
     'chance_corrected_stability']])
display(Image(filename=str(OUT / 'selection_comparison.png')))
display(Image(filename=str(OUT / 'stability_and_sparsity.png')))"""),
    nbf.v4.new_markdown_cell("""## Checkpoint and median reference

MAE is evaluated on natural log(1 + shares). The median is computed on training
targets only. It is the MAE-optimal constant on those training observations.
All six checkpoint predictors are evaluated using the same 2000 block-bootstrap draws."""),
    nbf.v4.new_code_cell("""display(pd.DataFrame(dev['checkpoint']['scores']).T)
display(pd.DataFrame(dev['checkpoint']['contrasts']).T)"""),
    nbf.v4.new_markdown_cell("""## Simulation: true support is known

There are five active coefficients among 44 inputs, with seven correlated
distractors per active input and four independent noise inputs. Noise SD is 1.
Each independent dataset has 500 training and 2000 fresh test observations.
Precision and recall are calculated against the five true nonzero coefficients.
Intervals resample independent simulation datasets, not dependent feature-pair overlaps."""),
    nbf.v4.new_code_cell("""sim = pd.read_csv(OUT / 'simulation_summary.csv')
display(sim[['rho', 'setting', 'datasets', 'precision', 'precision_lo', 'precision_hi',
             'recall', 'recall_lo', 'recall_hi', 'selected']])
display(Image(filename=str(OUT / 'simulation_recovery.png')))"""),
    nbf.v4.new_markdown_cell("""## One-shot final holdout

The 0.01 absolute log-MAE tolerance was fixed before final scoring. It is a
transparent design choice, not an economically calibrated margin. Both planned
elastic-net-minus-lasso comparisons are reported. Upper endpoint < 0.01 supports
the one-sided tolerance criterion; it does not prove symmetric equivalence.

This cell only reads saved scores. It never invokes the final scoring stage."""),
    nbf.v4.new_code_cell("""path = OUT / 'final_holdout_results.json'
if path.exists():
    final = json.loads(path.read_text())
    display(pd.DataFrame(final['scores']).T)
    display(pd.DataFrame(final['contrasts']).T)
    print('Final evaluation lock:', (OUT / 'final_evaluation_lock.json').exists())
    display(Image(filename=str(OUT / 'prediction_comparison.png')))
else:
    print('Final holdout is not scored. Review the frozen rules first.')"""),
    nbf.v4.new_markdown_cell("""## Interpretation and limits

Inspect list sizes alongside raw Jaccard overlap; dense lists overlap mechanically.
Chance-corrected stability is a complementary descriptive measure. No result here
establishes causality in the news data. Training refits condition on fixed tuning.
The supplied topic features, uneven share exposure time and temporal drift remain
limitations. Simulation conclusions apply to the stated linear Gaussian design.

Data: UCI Online News Popularity, CC BY 4.0.
https://archive.ics.uci.edu/dataset/332/online+news+popularity

Chance-corrected stability: Nogueira, Sechidis and Brown (2018).
https://jmlr.org/papers/v18/17-514.html

AI use: Codex implemented and ran the update. Team members should review the code
and outputs before stating independent verification."""),
]
nbf.write(nb, ROOT / "notebooks" / "feedback_analysis.ipynb")
print(ROOT / "notebooks" / "feedback_analysis.ipynb")
