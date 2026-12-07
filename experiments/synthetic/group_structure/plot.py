"""Matrix construction and one-matrix ARI/PCA progression; PCA never defines clusters."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from experiments.common import arrays


def render(output):
    data = arrays(output / 'inputs/matrix.npz')
    scores = pd.read_csv(output / 'metrics.csv')
    points = pd.read_csv(output / 'plot_points.csv')
    sns.set_theme(context='paper', style='ticks', font_scale=.8)
    figure = plt.figure(figsize=(11, 4.2), layout='constrained')
    grid = figure.add_gridspec(2, 6)
    colors = sns.color_palette('colorblind', 4)
    order = np.argsort(data['row_labels'], kind='stable')
    maximum = np.abs(data['truth']).max()
    for index, (matrix, title) in enumerate(((data['profiles'], 'Four row groups'),
                  (data['signal'][order], 'Balanced group membership'),
                  (data['context'], 'Shuffled + noise + 40% observed'))):
        axis = figure.add_subplot(grid[0, index * 2:index * 2 + 2])
        image = axis.imshow(matrix, cmap='RdBu_r', vmin=-maximum, vmax=maximum, aspect='auto')
        axis.set(xlabel='Column', ylabel='Group' if index == 0 else 'Row', title=title)
        if index == 0:
            figure.colorbar(image, ax=axis, shrink=.6, fraction=.025, label='Value')
            axis.text(-.15, 1.1, 'a.', transform=axis.transAxes, fontweight='bold')
    axis = figure.add_subplot(grid[1, 0])
    axis.plot(scores.layer, scores.ari, color='#2476b4', marker='o', markersize=3)
    axis.set(xlabel='Attention block', ylabel='K-means ARI', xticks=[0, 2, 4, 6, 8])
    axis.text(-.3, 1.1, 'b.', transform=axis.transAxes, fontweight='bold')
    for index, layer in enumerate((0, 2, 4, 6, 8), 1):
        axis = figure.add_subplot(grid[1, index])
        current = points[points.layer == layer]
        for group, marker in enumerate(('o', 's', '^', 'D')):
            selected = current[current.group == group]
            axis.scatter(selected.pc1, selected.pc2, color=colors[group], marker=marker, s=15)
        axis.set(xlabel='PC1', ylabel='PC2', title=f"{'Before attention' if layer == 0 else 'Block ' + str(layer)}\nARI = {current.ari.iloc[0]:.3f}")
    sns.despine(fig=figure)
    for extension in ('png', 'pdf'):
        figure.savefig(output / f'group_structure.{extension}', dpi=220)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    render(parser.parse_args().output)
