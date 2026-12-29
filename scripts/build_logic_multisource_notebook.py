"""Build the read-only Stage 15 development notebook."""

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
        markdown("""# MathRank Logic — multi-source feasibility and budget-aware ranking

This notebook reads only development outputs. Stage 14's sealed test and the newly sealed Dartagnan source are never opened here. Source files from different generators are counted separately; only SMPT has fully checked native query–document relations. No learning model was trained because this diversity gate was not met."""),
        code("""from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path.cwd()
assert (root / 'configs/logic_multisource.yaml').exists(), 'Run from repository root'
data = root / 'data/logic_multisource'
reports = root / 'reports/logic'
figures = reports / 'figures'
figures.mkdir(exist_ok=True)
manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
summary = json.loads((data / 'ranking_manifest.json').read_text(encoding='utf-8'))
qrels = pd.read_parquet(data / 'native_qrels.parquet')
ranking = pd.read_csv(reports / 'ranking_results.csv')
ablation = pd.read_csv(reports / 'ablation_results.csv')
intervals = pd.read_csv(reports / 'paired_intervals.csv')
print('Independent generators in the archive audit:', sorted(manifest['audit']))
print('Selected external dev:', manifest['selected_dev_by_generator'])
print('Native positive sources:', summary['dev_source_generators_with_native_positive_pairs'])
print('Native evaluation:', summary['native_documents'], 'documents,', summary['native_queries_with_positive'], 'positive queries,', summary['complete_pair_labels'], 'full labels')"""),
        markdown("""## Source diversity and label coverage

Different files from the same generator are not counted as independent sources. The sealed Dartagnan source has hashes and metadata only. Bromberger and c-inference remain feasibility probes: there is no justified cross-file variable correspondence or native positive-pair mapping for them. The 140 positive queries below all come from SMPT, so a cross-generator generalization claim would be unsupported."""),
        code("""probe = pd.read_csv(reports / 'multisource_source_probe.csv')
print(probe.groupby(['source_generator','status','opposite_status'], dropna=False).size().to_string())
positives = qrels[qrels.status == 'UNSAT']
counts = positives.groupby('query_family').query_id.nunique().sort_values()
fig, ax = plt.subplots(figsize=(9, 5))
counts.plot.barh(ax=ax, color='#4066a2')
ax.set(xlabel='Queries with at least one confirmed implication', ylabel='Source model', title='Native dev positive coverage')
fig.tight_layout()
fig.savefig(figures / 'stage15_positive_queries.png', dpi=150)
plt.show()
print(qrels.status.value_counts().to_string())"""),
        markdown("""## Verification cost

UNSAT proves directional implication. SAT has a replayed counterexample. There are no UNKNOWN outcomes in the 111,890-pair native evaluation pool. The plotted cost is the measured Z3 solve time; request latency below also includes query preparation, ranking, conversion and model replay."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for status, color in [('SAT','#a54e5d'), ('UNSAT','#267a66')]:
    values = qrels.loc[qrels.status == status,'solve_ms'].clip(lower=1e-4)
    axes[0].hist(np.log10(values), bins=35, alpha=.7, color=color, label=status)
axes[0].set(xlabel='log10 solve milliseconds', ylabel='Pairs', title='Cost by result')
axes[0].legend()
qrels.boxplot(column='solve_ms', by='status', ax=axes[1], showfliers=False)
axes[1].set(xlabel='Result', ylabel='Solve milliseconds', title='Central cost range')
fig.suptitle('')
fig.tight_layout()
fig.savefig(figures / 'stage15_solver_cost.png', dpi=150)
plt.show()
print(qrels.groupby('status').solve_ms.quantile([.05,.5,.95]).unstack().round(3))"""),
        markdown("""## Verified Recall and full warm latency

Every method uses the same fixed native dev corpus and 140 queries with positives. The live query timer includes feature preparation, ranking and incremental SMT verification; the first check finishing after a deadline is charged but its result is not credited. Methods rotate across successive queries to reduce method-order drift. A prior sequential-order run is retained as a timing diagnostic because sub-20 ms results varied on this Windows workstation. Oracle ordering uses inaccessible complete labels and costs, so it is only a diagnostic bound. Rows marked `not_trained_diversity_gate` are missing results, not zero scores."""),
        code("""measured = ranking[ranking.status == 'measured_dev']
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for method, group in measured.groupby('method'):
    if method.startswith('Ablation:'):
        continue
    group = group.sort_values('budget_ms')
    axes[0].plot(group.budget_ms, group.verified_recall, marker='o', label=method)
    axes[1].plot(group.budget_ms, group.p95_latency_ms, marker='o', label=method)
axes[0].set(xlabel='Budget (ms)', ylabel='Verified Recall', title='Confirmed results under budget')
axes[1].set(xlabel='Budget (ms)', ylabel='P95 actual latency (ms)', title='Overruns are charged')
for ax in axes:
    ax.grid(alpha=.2)
axes[1].legend(bbox_to_anchor=(1.03,1), loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(figures / 'stage15_ranking_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print(ranking[(ranking.budget_ms == 20) & ranking.status.notna()][['method','verified_recall','p95_latency_ms','index_build_s','status']].round(3).to_string(index=False))"""),
        markdown("""## Symbolic ablations and uncertainty

The enhanced index combines canonical linear bounds, bounded DNF, exact-atom subset trie, inverted postings and cached sound proofs. Each ablation has its own measured index build and live query run. Paired intervals resample the five SMPT origin families, not independent source generators; they are descriptive and cannot establish generalization across applications."""),
        code("""fig, ax = plt.subplots(figsize=(8, 4))
for method, group in ablation.groupby('method'):
    ax.plot(group.budget_ms, group.verified_recall, marker='o', label=method)
ax.set(xlabel='Budget (ms)', ylabel='Verified Recall', title='Symbolic index ablations')
ax.grid(alpha=.2)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(figures / 'stage15_symbolic_ablation.png', dpi=150)
plt.show()
print(intervals[intervals.budget_ms.isin([10, 50])].round(3).to_string(index=False))
print('Sound proofs:', summary['proofs'])"""),
        markdown("""## Variation across SMPT origin families

These are different Petri-net model families from one generator, so even consistent family-level gains would not demonstrate transfer to another generator. The chart keeps the same fully checked pool and contrasts the actual 20/50 ms operating points."""),
        code("""per_query = pd.read_parquet(data / 'ranking_per_query.parquet')
family = per_query[
    per_query.method.isin(['BM25', 'Strong symbolic'])
    & per_query.budget_ms.isin([20, 50])
].groupby(['origin_family', 'method', 'budget_ms']).verified_recall.mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, budget in zip(axes, [20, 50]):
    table = family.xs(budget, level='budget_ms').unstack('method').sort_index()
    table.plot.bar(ax=ax, rot=30)
    ax.set(xlabel='Origin family', ylabel='Verified Recall', title=f'{budget} ms')
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(figures / 'stage15_family_results.png', dpi=150)
plt.show()
print(family.unstack(['method', 'budget_ms']).round(3).to_string())"""),
        markdown("""## Decision

The native positive data have the requested query count but only one independent generator. Bromberger files are themselves source-derived slacks of other problems, and their shared variable spellings do not establish native cross-file implication. c-inference is much larger and one of two selected files did not resolve the negated-formula probe. The new Dartagnan source is sealed and has no opened labels. Consequently the requested logistic and CatBoost models, cost predictor and budget-aware ranker are not trained or scored. A future study needs source-specific semantic mappings and complete held-out labels before opening either sealed test."""),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = ROOT / "notebooks/11_budget_aware_ranking.ipynb"
    nbf.write(notebook, path)
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--fix", str(path)], check=True
    )
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    return path


if __name__ == "__main__":
    print(build())
