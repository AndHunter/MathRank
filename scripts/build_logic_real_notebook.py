"""Build the read-only Stage 14 development analysis notebook."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build() -> Path:
    markdown = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    cells = [
        markdown("""# MathRank Logic: real SMT-LIB pilot

This notebook examines development data only. The new test is sealed by source-file hashes; no test qrels or metrics are read. Source-file pairs are kept separate from project-generated transformations. Run the preparation and benchmark scripts first."""),
        code("""from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = Path.cwd()
assert (root / 'configs/logic_real.yaml').exists(), 'Run from repository root'
data = root / 'data/logic_real'
reports = root / 'reports/logic'
figures = reports / 'figures'
figures.mkdir(parents=True, exist_ok=True)
manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
result = json.loads((reports / 'real_results_manifest.json').read_text(encoding='utf-8'))
formulas = pd.read_parquet(data / 'formulas.parquet', columns=['formula_id','split','origin_family','logic','num_variables','num_constraints','ast_size'])
dev = formulas[formulas.split == 'dev'].copy()
qrels = pd.read_parquet(data / 'dev_qrels.parquet')
scaling = pd.read_csv(reports / 'scaling_results.csv')
print('Split counts:', manifest['counts_by_split'])
print('Dev pool:', result['dev_documents'], 'documents,', result['dev_queries'], 'queries,', result['complete_pairs'], 'checked pairs')
print('Outcomes:', result['status_counts'])"""),
        markdown("""## Source diversity and leakage boundary

Parameter variants of one originating formal system share a split. The chart uses dev only. The preparation step removes normalized duplicates; the test seal records IDs and checksums without opening implication labels."""),
        code("""counts = dev.origin_family.value_counts().sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
counts.plot.barh(ax=ax, color='#4066a2')
ax.set(xlabel='Accepted formulas', ylabel='Source origin family', title='Development formulas')
fig.tight_layout()
fig.savefig(figures / 'real_dev_families.png', dpi=150)
plt.show()"""),
        markdown("""## Complete directional checks and solver cost

UNSAT proves query implies document. For SAT, the extracted model is replayed against the query and negated document; UNKNOWN is unresolved, never a negative. Macro Verified Recall excludes queries with UNKNOWN or no non-self positives. Conversion, solver and model replay timings are stored separately."""),
        code("""print(qrels.status.value_counts().to_string())
print('Queries with positives and complete labels:', result['fully_decided_queries_with_positive'])
print('Unknown exclusions:', result['excluded_unknown_queries'], 'zero-positive exclusions:', result['excluded_zero_positive_queries'])
print('Counterexample replay P50/P95 (ms):', qrels.loc[qrels.status == 'SAT', 'model_ms'].quantile([.5, .95]).to_dict())
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for status, color in [('SAT', '#ad6773'), ('UNSAT', '#32856b')]:
    values = qrels.loc[qrels.status == status, 'solve_ms'].clip(lower=1e-4)
    axes[0].hist(np.log10(values), bins=35, alpha=.65, label=status, color=color)
axes[0].set(xlabel='log10 solver milliseconds', ylabel='Pairs', title='Solver time by outcome')
axes[0].legend()
axes[1].scatter(qrels.conversion_ms, qrels.solve_ms, s=4, alpha=.2)
axes[1].set(xlabel='Conversion milliseconds', ylabel='Solver milliseconds', title='Per-pair cost')
fig.tight_layout()
fig.savefig(figures / 'real_verification_cost.png', dpi=150)
plt.show()"""),
        markdown("""## Structural features and cost

AST size is cheap to obtain, but correlation with elapsed time is not a calibrated runtime forecast. In particular, solver state and hardware can change the relationship."""),
        code("""ast = dev.set_index('formula_id').ast_size.to_dict()
size = [ast[q] + ast[d] for q, d in zip(qrels.query_id, qrels.doc_id)]
rho = spearmanr(size, qrels.solve_ms).statistic
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(size, qrels.solve_ms, s=4, alpha=.2, color='#544f9b')
ax.set(xlabel='Query + document AST nodes', ylabel='Solver milliseconds', title=f'AST size and cost; Spearman rho={rho:.3f}')
fig.tight_layout()
fig.savefig(figures / 'real_ast_cost.png', dpi=150)
plt.show()"""),
        markdown("""## Verified recall under call and measured time limits

All methods use the same fixed dev pool. Warm time includes query preprocessing, ranking and incremental SMT. Cold P95 additionally includes corpus parsing and index build. Oracle Ranking uses privileged complete labels and costs only to show headroom. The fixed BM25/cost heuristic is an untrained proxy, not a calibrated probability/time model."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for method, group in scaling.groupby('method'):
    for ax, budget_type in zip(axes, ['SMT calls', 'elapsed ms']):
        rows = group[group.budget_type == budget_type].sort_values('budget')
        ax.plot(rows.budget, rows.verified_recall, marker='o', ms=3, label=method)
for ax, title in zip(axes, ['SMT calls', 'Measured elapsed milliseconds']):
    ax.set(xlabel=title, ylabel='Mean Verified Recall', ylim=(-.02, 1.02))
    ax.grid(alpha=.2)
axes[1].legend(bbox_to_anchor=(1.03, 1), loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(figures / 'real_budget_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print(scaling[(scaling.budget_type == 'elapsed ms') & (scaling.budget == 100)][['method','verified_recall','p95_latency_ms','mean_calls','index_build_s','peak_rss_mb']].round(3).to_string(index=False))"""),
        markdown("""## Interpretation and limitations

Read gains at matched wall time, then inspect cold cost and memory. Fewer solver calls alone do not prove speedup. This pilot is dominated by QF_LIA source families and has sparse positives; compact explicitly licensed QF_LRA formulas with tractable checks were unavailable under the fixed curation rule. E5 truncates long formulas at 512 tokens. The sealed test remains untouched for a later confirmatory study."""),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = ROOT / "notebooks/10_real_logic_benchmark.ipynb"
    nbf.write(notebook, path)
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--fix", str(path)], check=True
    )
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    return path


if __name__ == "__main__":
    print(build())
