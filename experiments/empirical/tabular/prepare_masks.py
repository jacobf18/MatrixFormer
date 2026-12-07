"""Regenerate the registered mask families from checksummed complete truth matrices."""

import argparse
from pathlib import Path

import numpy as np

from experiments.common import arrays, read_json, save_arrays, verified_path, sha256
from experiments.prepare import Bundle
from .masks import family_state, mask_at_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Frozen tabular bundle providing cohort, truth and registered cases')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.data / 'manifest.json')
    bundle = Bundle(args.output, 'tabular')
    cached_key, state = None, None
    for case in manifest['cases']:
        truth_path = verified_path(args.data, case['truth'], manifest['files'])
        bundle.copy(truth_path, case['truth'], manifest['files'][case['truth']])
        key = case['suite'], case['dataset'], case['pattern'], case['mask_seed']
        if key != cached_key:
            state = family_state(np.load(truth_path, allow_pickle=False).astype(float), case['pattern'], case['mask_seed'])
            cached_key = key
        mask, diagnostics = mask_at_rate(state, case['missingness'])
        original = arrays(verified_path(args.data, case['mask'], manifest['files']))
        expected = np.unpackbits(original['packed'], count=mask.size).astype(bool).reshape(mask.shape)
        np.testing.assert_array_equal(mask, expected, err_msg=f"Mask drift: {case['case_id']}")
        save_arrays(bundle.root / case['mask'], packed=np.packbits(mask), shape=np.asarray(mask.shape))
        bundle.manifest['files'][case['mask']] = sha256(bundle.root / case['mask'])
        bundle.manifest['cases'].append(case)
    bundle.manifest['protocol'] = manifest['protocol']
    bundle.manifest['excluded_cases'] = manifest.get('excluded_cases', [])
    for excluded in bundle.manifest['excluded_cases']:
        for field in ('truth', 'mask'):
            relative = excluded['case'][field]
            bundle.copy(verified_path(args.data, relative, manifest['files']), relative, manifest['files'][relative])
    bundle.finish()


if __name__ == '__main__':
    main()
