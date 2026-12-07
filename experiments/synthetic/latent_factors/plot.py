"""Layerwise factor readout with matrix-level Student-t intervals."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
import seaborn as sns

from experiments.common import arrays, read_json, verified_path


def filmstrip(output, frame, axis_name):
    records = [read_json(path) for path in (output / 'records').rglob('matrixformer.json')]
    examples = [(record, arrays(verified_path(output, record['prediction'],
                {record['prediction']: record['prediction_sha256']}))) for record in records
                if record['status'] == 'ok' and record['case']['seed'] == 0 and record['case']['ratio'] == '1/64']
    if not examples:
        return
    figure, axes = plt.subplots(1, 6, figsize=(11, 2.1), layout='constrained')
    selected = frame[frame.axis == axis_name]
    for ratio, group in selected.groupby('ratio', sort=False):
        summary = group.groupby('layer').r2.agg(['mean', 'std', 'count'])
        error = t.ppf(.975, summary['count'] - 1) * summary['std'] / np.sqrt(summary['count'])
        axes[0].errorbar(summary.index, summary['mean'], yerr=error.fillna(0), label=ratio, capsize=1, lw=1)
    axes[0].set(xlabel='Attention block', ylabel='Held-out factor R²', xticks=[0, 2, 4, 6, 8])
    axes[0].legend(title='Rank / size', fontsize=6, title_fontsize=6, frameon=False)
    colors = {128: '#8fbce8', 256: '#2784bd', 512: '#0f3a6b'}
    for axis, layer in zip(axes[1:], (0, 2, 4, 6, 8)):
        for record, saved in sorted(examples, key=lambda item: item[0]['case']['size']):
            axis.scatter(saved[f'{axis_name}_target'][:, 0], saved[f'{axis_name}_decoded_layer{layer}'][:, 0],
                         s=3, alpha=.4, color=colors[record['case']['size']], rasterized=True)
        axis.plot([-4, 4], [-4, 4], color='gray', lw=.6, linestyle='--')
        axis.set(title=f'Layer {layer}', xlabel='True factor', ylabel='Decoded factor',
                 xlim=(-4, 4), ylim=(-4, 4), xticks=[-4, 0, 4], yticks=[-4, 0, 4], aspect='equal')
    sns.despine(fig=figure)
    for extension in ('png', 'pdf'):
        figure.savefig(output / f'latent_factors_{axis_name}_filmstrip.{extension}', dpi=220)
    plt.close(figure)


def render(output):
    frame = pd.read_csv(output / 'r2_by_layer.csv')
    sns.set_theme(context='paper', style='ticks')
    for axis_name in ('row', 'column'):
        figure, axis = plt.subplots(figsize=(4, 3), layout='constrained')
        for ratio, group in frame[frame.axis == axis_name].groupby('ratio', sort=False):
            summary = group.groupby('layer').r2.agg(['mean', 'std', 'count'])
            error = t.ppf(.975, summary['count'] - 1) * summary['std'] / np.sqrt(summary['count'])
            axis.errorbar(summary.index, summary['mean'], yerr=error.fillna(0), label=ratio, marker='o', capsize=2)
        axis.set(xlabel='Attention block', ylabel='Held-out factor R²', xticks=[0, 2, 4, 6, 8])
        axis.legend(title='Rank / size', frameon=False)
        sns.despine(fig=figure)
        for extension in ('png', 'pdf'):
            figure.savefig(output / f'latent_factors_{axis_name}.{extension}', dpi=220)
        plt.close(figure)
        filmstrip(output, frame, axis_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    render(parser.parse_args().output)
