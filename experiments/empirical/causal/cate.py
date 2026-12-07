"""Panel adaptation: control-only mu0 for completion, fitted CATE for effect error."""

import numpy as np
from functools import lru_cache

from experiments.common import seed_everything, sha256
from .cate_prediction import untreated_mean


DESIGNS = [f'CPS/causal_eval/{outcome}_{treatment}'
           for outcome in ('hours', 'log_wage', 'urate')
           for treatment in ('abort_ban', 'min_wage', 'open_carry')]
DESIGNS += ['prop99/causal_eval/ca_simul', 'prop99/causal_eval/ca_stagg', 'kansas/causal_eval/kansas_factor_r3_200']


@lru_cache(maxsize=1)
def causal_checkpoint():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download('vdblm/causalpfn', 'causalpfn_v0.pt', revision='83aad07da1cb077cfda4236878a1b07dc9f72a54')
    if sha256(path) != '4f0f53717f1c62426fe98faa0459d33bc8f9862a87e8484ca3869ca899e7841d':
        raise ValueError('CausalPFN checkpoint checksum mismatch')
    return path


def complete(method, observed, truth, mask, case, device):
    pre = ~mask.any(axis=0)
    if not pre.any():
        raise ValueError('CATE panel adaptation needs observed pre-treatment covariates')
    features = observed[:, pre].astype(np.float32)
    results = {}
    for mode in ('mu0', 'effect'):
        completed = observed.copy()
        for column in np.flatnonzero(mask.any(axis=0)):
            treated = mask[:, column]
            if treated.all():
                raise ValueError('Period has no control units')
            seed_everything(1_000_000 * DESIGNS.index(case['design']) + 1000 * case['draw'] + int(column))
            if method == 'T-learner':
                from .wrappers.wrap_metalearners import TLearnerWrapper

                estimator = TLearnerWrapper(hpo=False)
            else:
                from .wrappers.wrap_causalpfn import CausalPFNWrapper

                estimator = CausalPFNWrapper(device=device, model_path=causal_checkpoint())
            outcomes = truth[:, column].astype(np.float32)
            treatment = treated.astype(np.float32)
            estimator.fit(features, treatment, outcomes)
            if mode == 'mu0':
                completed[treated, column] = untreated_mean(estimator, method, features, treatment, outcomes, features[treated])
            else:
                effects, unused, unused = estimator.predict(features[treated])
                completed[treated, column] = outcomes[treated] - np.asarray(effects, dtype=float)
        if not np.isfinite(completed).all():
            raise ValueError('Nonfinite CATE prediction')
        results[mode] = completed
    return results
