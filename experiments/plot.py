"""Plot checked empirical summary.csv files without reading historical result archives."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


NAMES = {'matrixformer': 'MatrixFormer', 'knn': 'K-NN', 'missforest': 'MissForest',
         'softimpute': 'SoftImpute', 'mice': 'MICE', 'ice': 'ICE', 'gain': 'GAIN',
         'miwae': 'MIWAE', 'notmiwae': 'not-MIWAE', 'hyperimpute': 'HyperImpute',
         'SVD': 'Biased MF', 'MF': 'MF', 'SVDpp': 'SVD++', 'sdid': 'SDiD', 'sc': 'SC',
         'did': 'DiD', 'kernel_ridge': 'Kernel ridge', 'logit_ridge': 'Logit kernel ridge'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--panel', default='Overall', help='Tabular panel name')
    args = parser.parse_args()
    frame = pd.read_csv(args.summary)
    if 'panel' in frame:
        frame = frame[frame.panel == args.panel]
    if frame.empty:
        raise SystemExit('No complete results for this panel; inspect coverage.csv before plotting.')
    keys = [name for name in ('suite', 'dataset', 'selection', 'budget', 'metric') if name in frame]
    args.output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='ticks', context='paper')
    for labels, group in frame.groupby(keys):
        if not isinstance(labels, tuple):
            labels = (labels,)
        group = group.sort_values('value', ascending=group.metric.iloc[0] != 'r2')
        figure, axis = plt.subplots(figsize=(max(4, .65 * len(group)), 3.2), layout='constrained')
        positions = np.arange(len(group))
        values = group.value.to_numpy()
        axis.bar(positions, values, color=['#2784bd' if method == 'matrixformer' else '#a6a6a6' for method in group.method], width=.65)
        available = group.ci_low.notna() & group.ci_high.notna()
        axis.errorbar(positions[available], values[available],
                      yerr=[np.maximum(0, values[available] - group.ci_low[available].to_numpy()),
                            np.maximum(0, group.ci_high[available].to_numpy() - values[available])],
                      fmt='none', ecolor='black', capsize=2, linewidth=.8)
        axis.set_xticks(positions, [NAMES.get(method, method) for method in group.method], rotation=45, ha='right')
        axis.set(ylabel=group.metric.iloc[0], title=' / '.join(map(str, labels)))
        sns.despine(fig=figure)
        name = '_'.join(map(str, labels)).replace('/', '_').replace(' ', '_')
        for extension in ('png', 'pdf'):
            figure.savefig(args.output / f'{name}.{extension}', dpi=220)
        plt.close(figure)


if __name__ == '__main__':
    main()
