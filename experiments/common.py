"""Checked inputs, immutable run identities, atomic outputs and model loading."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import signal
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
CHECKPOINT_SHA256 = '933850d7941afe58e5bdf838424ec7160cef9764fbcb26c6462c61c5648a3859'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def input_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Input must be inside the data bundle: {relative}')
    return path


def verified_path(root, relative, hashes):
    path = input_path(root, relative)
    if sha256(path) != hashes[relative]:
        raise ValueError(f'Input checksum mismatch: {relative}')
    return path


def arrays(path):
    with np.load(path, allow_pickle=False) as stored:
        return dict(stored)


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parser(description, methods):
    result = argparse.ArgumentParser(description=description)
    result.add_argument('--data', type=Path, required=True, help='Prepared suite directory with manifest.json')
    result.add_argument('--output', type=Path, required=True)
    result.add_argument('--methods', nargs='+', choices=methods, default=['matrixformer'])
    result.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    result.add_argument('--precision', default='amp_bfloat16', choices=['float32', 'amp_bfloat16'])
    result.add_argument('--checkpoint', type=Path, help='Optional local checkpoint; otherwise pinned Hugging Face release')
    result.add_argument('--config', type=Path)
    result.add_argument('--threads', type=int, default=1)
    result.add_argument('--limit', type=int, help='Smoke run: first N cases in this shard; output is marked partial')
    result.add_argument('--shard-index', type=int, default=0)
    result.add_argument('--shards', type=int, default=1)
    result.add_argument('--retry-failed', action='store_true')
    result.add_argument('--timeout-seconds', type=int, default=7200,
                        help='Per-case wall-time alarm (Linux); failed cases remain visible')
    return result


def load_model(args, max_rows=2000, max_cols=1000):
    from matrixformer import MatrixFormer
    from matrixformer.artifacts import manifest

    options = dict(device=args.device, precision=args.precision, max_rows=max_rows, max_cols=max_cols)
    if args.checkpoint:
        return MatrixFormer.from_checkpoint(args.checkpoint, config=args.config, **options)
    if manifest()['model']['checkpoint_sha256'] != CHECKPOINT_SHA256:
        raise ValueError('The default model release changed; pass the paper checkpoint/config explicitly')
    return MatrixFormer.from_pretrained(**options)


def source_hashes():
    paths = [path for base in (ROOT, ROOT.parent / 'src/matrixformer')
             for path in base.rglob('*.py') if '__pycache__' not in path.parts]
    paths += [ROOT / 'empirical/llm/task_orders.json',
              ROOT / 'empirical/causal/reference_scale.json',
              ROOT.parent / 'src/matrixformer/assets/checkpoints.json',
              ROOT.parent / 'src/matrixformer/assets/borders.pt']
    return {str(path.relative_to(ROOT.parent)): sha256(path) for path in sorted(paths)}


def environment():
    packages = {}
    for name in ('numpy', 'scipy', 'pandas', 'torch', 'scikit-learn', 'hyperimpute',
                 'miceforest', 'cornac', 'scikit-surprise', 'synthdid', 'notmiwae-pytorch',
                 'causalpfn', 'econml', 'lightgbm', 'xgboost', 'catboost', 'seaborn', 'matplotlib'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(python=platform.python_version(), packages=packages)


class Run:
    def __init__(self, args, cases):
        import torch
        from threadpoolctl import threadpool_limits
        from matrixformer.artifacts import manifest

        if args.threads < 1 or args.shards < 1 or not 0 <= args.shard_index < args.shards:
            raise ValueError('Invalid thread/shard configuration')
        if args.limit is not None and args.limit < 1:
            raise ValueError('--limit must be positive')
        if getattr(args, 'timeout_seconds', 0) < 0:
            raise ValueError('--timeout-seconds must be nonnegative')
        if args.config and not args.checkpoint:
            raise ValueError('--config requires --checkpoint')
        if len(set(args.methods)) != len(args.methods):
            raise ValueError('Duplicate methods')
        if len({case['case_id'] for case in cases}) != len(cases):
            raise ValueError('Duplicate cases')
        torch.set_num_threads(args.threads)
        self.thread_limit = threadpool_limits(limits=args.threads)
        if args.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        self.args = args
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / '.lock').open('w')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        options = {key: value for key, value in vars(args).items()
                   if key not in ('output', 'data', 'retry_failed', 'checkpoint', 'config')}
        identity = dict(options=options, data_sha256=sha256(args.data / 'manifest.json'),
                        checkpoint_sha256=sha256(args.checkpoint) if args.checkpoint else CHECKPOINT_SHA256,
                        config_sha256=sha256(args.config or args.checkpoint.parent / 'config.json')
                        if args.checkpoint else manifest()['model']['config_sha256'],
                        source_sha256=source_hashes(), environment=environment())
        path = self.output / 'run.json'
        if path.exists() and read_json(path) != identity:
            raise ValueError('Run identity changed; use a different output directory')
        write_json(path, identity)
        self.identity_sha256 = sha256(path)
        self.cases = cases[args.shard_index::args.shards]
        self.expected = len(self.cases) * len(args.methods)
        if args.limit is not None:
            self.cases = self.cases[:args.limit]

    def record_path(self, case, method):
        return input_path(self.output / 'records', f"{case['case_id']}/{method}.json")

    def done(self, case, method):
        path = self.record_path(case, method)
        if not path.exists():
            return False
        record = read_json(path)
        if record['run_sha256'] != self.identity_sha256:
            raise ValueError(f'Stale result: {path}')
        if record['status'] == 'ok':
            verified_path(self.output, record['prediction'], {record['prediction']: record['prediction_sha256']})
            return True
        return not self.args.retry_failed

    @contextmanager
    def case(self, case, method):
        started = time.perf_counter()
        timeout = getattr(self.args, 'timeout_seconds', 0)
        def expired(signum, frame):
            raise TimeoutError(f'Case exceeded {timeout} seconds')
        old_handler = signal.signal(signal.SIGALRM, expired) if timeout else None
        if timeout:
            signal.alarm(timeout)
        try:
            yield
        except Exception as error:
            write_json(self.record_path(case, method), dict(case=case, method=method, status='failed',
                       error=f'{type(error).__name__}: {error}', seconds=time.perf_counter() - started,
                       run_sha256=self.identity_sha256))
            print(f"FAILED {case['case_id']} {method}: {error}", flush=True)
        finally:
            if timeout:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

    def save(self, case, method, scores, started, **prediction):
        record_path = self.record_path(case, method)
        path = record_path.with_suffix('.npz')
        save_arrays(path, **prediction)
        write_json(record_path, dict(case=case, method=method, status='ok', scores=scores,
                   seconds=time.perf_counter() - started, run_sha256=self.identity_sha256,
                   prediction=str(path.relative_to(self.output.resolve())) if path.is_absolute()
                   else str(path.relative_to(self.output)), prediction_sha256=sha256(path)))
        print(f"OK {case['case_id']} {method}: {scores}", flush=True)

    def finish(self):
        records = [read_json(path) for path in (self.output / 'records').rglob('*.json')]
        successes = sum(record['status'] == 'ok' for record in records)
        write_json(self.output / 'status.json', dict(expected=self.expected, attempted=len(records),
                   successful=successes, failed=len(records) - successes,
                   complete=successes == self.expected, partial=self.args.limit is not None))
        if len(records) != successes:
            raise SystemExit('Some cases failed. See records; fix dependencies/settings and use --retry-failed.')
