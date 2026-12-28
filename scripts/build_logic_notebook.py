"""Build the executable Stage 13 analysis notebook from verified artifacts."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

root = Path(__file__).resolve().parents[1]
cells = [
    nbf.v4.new_markdown_cell("""# MathRank Logic — Stage 13 feasibility

This notebook analyzes a **synthetic, solver-labelled pilot**. It does not retrain an encoder, use MathNet-Retrieve qrels, or claim scientific novelty. Generate artifacts first with `python scripts/run_logic_feasibility.py` and `python scripts/audit_logic_leakage.py`. All code cells run in order from the project root or `notebooks/`."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import hashlib, json
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path.cwd()
if not (ROOT / 'configs/logic.yaml').exists():
    ROOT = ROOT.parent
manifest = json.loads((ROOT / 'data/logic/manifest.json').read_text(encoding='utf-8'))
for name, digest in manifest['files'].items():
    assert hashlib.sha256((ROOT / 'data/logic' / name).read_bytes()).hexdigest() == digest
formulas = pd.read_parquet(ROOT / 'data/logic/formulas.parquet')
pairs = pd.concat([pd.read_parquet(ROOT / 'data/logic' / f'{split}.parquet') for split in ('train','dev','test','ood')])
qrels = pd.read_parquet(ROOT / 'data/logic/retrieval_qrels.parquet')
results = pd.read_csv(ROOT / 'reports/logic/baseline_results.csv')
manifest['summary']"""),
    nbf.v4.new_markdown_cell("""## Split integrity and label composition

The split unit is the source family. There are 300 formulas in 25 families and 3,300 ordered, non-self within-family pairs. OOD formulas add a coupled `x+y` half-space. The retrieval corpus is the held-out test slice; qrels include **every comparable typed query-document pair**, so Recall denominators are known for this corpus. Same-ID documents and cross-domain comparisons are excluded."""),
    nbf.v4.new_code_cell("""assert formulas.groupby('family_id').split.nunique().max() == 1
assert len(formulas) == 300 and len(pairs) == 3300
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
formulas.split.value_counts().reindex(['train','dev','test','ood']).plot.bar(ax=axes[0], title='Formulas by split')
pairs.relation.value_counts().plot.bar(ax=axes[1], title='Ordered pair labels')
for ax in axes: ax.tick_params(axis='x', labelrotation=35)
plt.tight_layout(); plt.show()"""),
    nbf.v4.new_markdown_cell(
        """The label distribution is imbalanced: equivalences are rare. Pair direction is preserved; reversing a FORWARD pair yields REVERSE. The 80-direction cvc5 sample checks an independent solver implementation. This is a sample audit, not a proof of all labels."""
    ),
    nbf.v4.new_code_cell("""print('Independent audit:', manifest['summary']['independent_solver_audit'])
print('Shortcut audit:', manifest['summary']['shortcut_audit'])
print('Qrels:', qrels.relation.value_counts().to_dict())
leakage = json.loads((ROOT/'reports/logic/leakage_audit.json').read_text(encoding='utf-8'))
print('Cross-split semantic overlap:', leakage['positive_cross_split_implications'])"""),
    nbf.v4.new_markdown_cell("""## Retrieval quality and verification budget

`forward` means the query entails the returned document, including equivalence. `equivalent` requires both directions. `verified_recall@B` measures relevant documents among the first B candidates sent to a verifier; for full SMT modes it uses the **pre-verification scan order**, while their ordinary Recall@K uses the fully verified ranking. This distinction prevents reporting oracle reranking as budgeted performance."""),
    nbf.v4.new_code_cell("""display(results[['method','queries','documents','forward_recall@5','forward_recall@10','equivalent_recall@10','verified_recall@5','verified_recall@10','solver_calls','p50_ms']].round(3))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(results.method, results['forward_recall@10']); axes[0].set_ylabel('Forward Recall@10')
axes[1].bar(results.method, results.p50_ms); axes[1].set_yscale('symlog'); axes[1].set_ylabel('P50 ms')
for ax in axes: ax.tick_params(axis='x', labelrotation=65)
plt.tight_layout(); plt.show()"""),
    nbf.v4.new_code_cell("""budgets = [1,5,10,20,50,100]
fig, ax = plt.subplots(figsize=(7,4))
for row in results.itertuples():
    values = results.loc[results.method == row.method, [f'verified_recall@{b}' for b in budgets]].iloc[0]
    ax.plot(budgets, values, marker='o', label=row.method)
ax.set(xlabel='Candidates verified (B)', ylabel='Verified Recall', ylim=(0,1.05))
ax.legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()"""),
    nbf.v4.new_markdown_cell("""## Interpretation

BM25 is very strong on this tiny corpus because constants identify source families. The full SMT scan yields perfect post-verification ranking but pays for every comparable candidate. A symbolic bound prefilter saves some calls. The frozen E5 run is available only when the pinned local checkpoint exists. These results do **not** justify a box model: the study needs real, licence-cleared formulas, more families, a harder fully labelled retrieval corpus, and strong cached symbolic baselines. See `reports/logic/feasibility_report.md` for measured values and limitations."""),
]
notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    },
)
nbf.write(notebook, root / "notebooks/09_logic_feasibility.ipynb")
if importlib.util.find_spec("ruff") is not None:
    path = root / "notebooks/09_logic_feasibility.ipynb"
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--fix", str(path)], check=True
    )
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
path = root / "notebooks/09_logic_feasibility.ipynb"
path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
