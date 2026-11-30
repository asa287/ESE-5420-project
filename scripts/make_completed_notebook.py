"""Create the English executed overview; the original final stage is never run."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
nb.cells = [
md("""# Are News Popularity Predictors Stable Across Resampled Training Data?

Completed analysis overview, including the submitted proposal and instructor feedback.
Use the pinned analysis environment and open this notebook from the repository root or notebooks folder. Original tuning,
800 paired fits, 90 simulation datasets, and final scoring are saved and audited.
**The final holdout was released once and is not scored by this notebook.**
Read [the reproduction guide](../docs/reproduction-guide.txt) for exact reproduction and scope changes. New forest,
correlation-group, and ranking analyses are explicitly post-release exploration.
"""),
code("""from pathlib import Path
import json, sys, subprocess
import pandas as pd
from IPython.display import display, Image
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
assert (root / 'analysis_results/final_evaluation_lock.json').exists()
display(pd.read_csv(root / 'analysis_results/results_table.csv'))
print('Final evaluation audit:')
print(json.dumps(json.loads((root / 'analysis_results/execution_manifest.json').read_text()), indent=2))
"""),
md("""## Core comparison: native support and final prediction

Minimum-MAE models are dense. The 1-SE rule produces smaller supports, but the final
MAE increases by 0.0273 (lasso) and 0.0207 (elastic net). Elastic net passes the fixed
0.01 tolerance against lasso at both penalty rules, without a consistent support
stability advantage. Pairwise overlaps are dependent descriptive observations.
"""),
code("""for name in ['selection_frequencies.png', 'stability_prediction.png']:
    display(Image(filename=str(root / 'paper/images' / name)))
final = json.loads((root / 'analysis_results/final_holdout_results.json').read_text())
display(pd.DataFrame(final['contrasts']).T)
"""),
md("""## Known-support simulation

Five signals, seven correlated distractors per signal, and four independent noise
inputs. There are 30 independent datasets at each correlation level. Precision and
recall refer to native support. Intervals resample independent datasets.
"""),
code("""display(pd.read_csv(root / 'analysis_results/simulation_summary.csv'))
display(Image(filename=str(root / 'paper/images/simulation_precision_recall.png')))
"""),
md("""## Exploratory proposal supplements

These analyses were specified after the original final release. They do not revise
the original protocol or score the final holdout. Correlation groups use only the
first 483 training days; exact same-size null inclusion probabilities account for
larger groups' higher chance of selection. Fixed-k rankings remain distinct from
native-support stability. The forest has 20 tuning settings, checkpoint-only
prediction evaluation, and checkpoint permutation importance. The proposal's
fallback is used for expensive forest resampling: no forest stability claim.
"""),
code("""subprocess.run([sys.executable, str(root / 'run_proposal_completion.py'), 'all'], check=True)
for name in ['correlation_groups.csv', 'group_stability.csv', 'ranking_sensitivity.csv']:
    print(name)
    display(pd.read_csv(root / 'completion_results' / name))
forest = json.loads((root / 'completion_results/forest_checkpoint_results.json').read_text())
print(json.dumps(forest, indent=2))
display(pd.read_csv(root / 'completion_results/forest_checkpoint_permutation_importance.csv').head(12))
"""),
md("""## Provenance and interpretation

UCI Online News Popularity (Fernandes et al., 2015), DOI 10.24432/C5NS3V, CC BY 4.0.
Derived analysis excludes uncertain share-statistic inputs, encodes missing lexical
ratios, applies fold-local preprocessing, and predicts log(1 + shares). No original
article text or URL list is redistributed. Stable associations are not causal
effects. AI use, design changes, limitations, related work, and code references
appear in `paper/main.pdf`. Human independent reruns have not been claimed.
"""),
]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "version": "3.12"}}
nbf.write(nb, root / "notebooks" / "completed_project.ipynb")
print("Wrote notebooks/completed_project.ipynb")
