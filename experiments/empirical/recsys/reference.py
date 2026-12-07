"""Frozen Cornac splits and test-user bootstrap used in the paper."""
from collections import OrderedDict
from cornac.data import Dataset
import numpy as np
REPLICATES = 1000
BOOTSTRAP_SEED = 0

def user_bootstrap_interval(values, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or (not np.isfinite(values).all()):
        raise ValueError('Require at least two finite user scores in a one-dimensional array')
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError('Require a positive integer bootstrap replicate count')
    generator = np.random.default_rng(seed)
    means = [values[generator.integers(0, len(values), size=len(values))].mean() for replicate in range(replicates)]
    (lower, upper) = np.percentile(means, [2.5, 97.5])
    return (float(lower), float(upper))

def frozen_datasets(path):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    (num_users, num_items) = map(int, arrays['shape'])
    user_map = OrderedDict(((index, index) for index in range(num_users)))
    item_map = OrderedDict(((index, index) for index in range(num_items)))
    datasets = []
    coordinates = []
    for subset in ('train', 'test'):
        triplets = tuple((arrays[f'{subset}_{field}'] for field in ('users', 'items', 'ratings')))
        (users, items, ratings) = triplets
        if not len(users) == len(items) == len(ratings) or not np.isfinite(ratings).all():
            raise ValueError(f'Invalid {subset} observations')
        if not ((users >= 0) & (users < num_users) & (items >= 0) & (items < num_items)).all():
            raise ValueError(f'Invalid {subset} indices')
        indices = users * num_items + items
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f'Duplicate {subset} coordinates')
        coordinates.append(indices)
        dataset = Dataset(num_users, num_items, user_map, item_map, triplets, seed=123)
        for (actual, expected) in zip(dataset.uir_tuple, triplets):
            np.testing.assert_array_equal(actual, expected)
        datasets.append(dataset)
    np.testing.assert_array_equal(np.unique(arrays['train_users']), np.arange(num_users))
    np.testing.assert_array_equal(np.unique(arrays['train_items']), np.arange(num_items))
    if np.intersect1d(*coordinates).size:
        raise ValueError('Train/test leakage')
    return datasets
