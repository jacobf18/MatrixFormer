"""Paper not-MIWAE adapter."""
import contextlib
import io
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from notmiwae_pytorch import NotMIWAE, Trainer
from notmiwae_pytorch.models import BaseMissingProcess
from notmiwae_pytorch.utils import set_seed, impute

class SelfMNARMissingProcess(BaseMissingProcess):
    """Self-MNAR propensity module mirroring ``MNARPattern`` from
    ``tabimpute.prior.training_set_generation``.

    The prior generates missingness as
        P(missing | x_j) = sigmoid(slope_j * x_j + beta_{0,j}),  slope_j in {-2,-1,+1,+2}
    with ``beta_{0,j}`` set so the column's empirical missing fraction is preserved.

    not-MIWAE works with the observed-side logit ``logit p(s=1|x) = -W * (x - b)``
    (see ``SelfMaskingProcess``). Equivalently, ``W = slope`` and ``b = -beta_0 / slope``.
    ``init_from_data`` populates ``W, b`` from the input matrix; both stay learnable
    so the ELBO can refine them during training.
    """

    def __init__(self, input_dim: int, feature_names=None, **kwargs):
        super().__init__(input_dim, feature_names)
        self.W = nn.Parameter(torch.ones(1, 1, input_dim))
        self.b = nn.Parameter(torch.zeros(1, 1, input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -self.W * (x - self.b)

    @torch.no_grad()
    def init_from_data(self, X: np.ndarray, mask: np.ndarray, candidate_magnitudes=(1.0, 2.0), seed: int | None=None) -> None:
        """Initialize ``W`` and ``b`` per the prior's MNARPattern recipe.

        Args:
            X: (n, d) data matrix with missing cells filled (e.g. with zeros).
            mask: (n, d) observation mask, 1 = observed, 0 = missing.
            candidate_magnitudes: magnitudes the prior samples from (default ``(1, 2)``).
            seed: optional seed for the slope-sign / magnitude draws.
        """
        rng = np.random.default_rng(seed)
        (n, d) = X.shape
        slopes = np.zeros(d, dtype=np.float64)
        b_vals = np.zeros(d, dtype=np.float64)
        for j in range(d):
            obs = mask[:, j].astype(bool)
            n_obs = int(obs.sum())
            if n_obs < 2 or n_obs >= n:
                continue
            x_obs = X[obs, j]
            if float(np.std(x_obs)) < 1e-08:
                continue
            p_miss = 1.0 - n_obs / n
            sign = float(rng.choice([-1.0, 1.0]))
            magnitude = float(rng.choice(np.asarray(candidate_magnitudes, dtype=np.float64)))
            slope = sign * magnitude
            beta_0 = -float(np.quantile(slope * x_obs, 1.0 - p_miss))
            slopes[j] = slope
            b_vals[j] = -beta_0 / slope
        device = self.W.device
        self.W.data.copy_(torch.tensor(slopes, dtype=self.W.dtype, device=device).view(1, 1, -1))
        self.b.data.copy_(torch.tensor(b_vals, dtype=self.b.dtype, device=device).view(1, 1, -1))

class NotMIWAEImputer:
    """
    NotMIWAE imputer adapted for tabimpute benchmark.
    Uses not-MIWAE (Missing Not At Random) for missing value imputation.
    """

    def __init__(self, latent_dim=50, hidden_dim=128, n_samples=20, out_dist='gauss', missing_process='self_mnar', n_epochs=100, batch_size=64, lr=0.001, n_impute_samples=1000, impute_solver='l2', device='cuda' if torch.cuda.is_available() else 'cpu', seed=42, verbose=False):
        """
        Initialize NotMIWAE imputer.

        Args:
            latent_dim: Dimension of the latent space
            hidden_dim: Dimension of hidden layers
            n_samples: Number of importance samples for training
            out_dist: Output distribution ('gauss', 'student_t', or 'bern')
            missing_process: Propensity model. ``'self_mnar'`` (default) instantiates
                ``SelfMNARMissingProcess`` to match the prior's self-MNAR pattern;
                other strings ('selfmasking', 'selfmasking_known_signs', 'linear',
                'nonlinear') are forwarded to the not-MIWAE factory unchanged.
            n_epochs: Number of training epochs
            batch_size: Batch size for training
            lr: Learning rate
            n_impute_samples: Number of importance samples for imputation
            impute_solver: Loss function for imputation ('l2' or 'l1')
            device: Device to use ('cuda' or 'cpu')
            seed: Random seed for reproducibility
            verbose: Whether to print training progress
        """
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.n_samples = n_samples
        self.out_dist = out_dist
        self.missing_process = missing_process
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.n_impute_samples = n_impute_samples
        self.impute_solver = impute_solver
        self.device = device
        self.seed = seed
        self.verbose = verbose
        self.model = None
        self.input_dim = None

    def _compute_mean_std(self, X, mask):
        """Compute mean and std from observed values only."""
        mean_X = np.zeros(X.shape[1])
        std_X = np.ones(X.shape[1])
        for i in range(X.shape[1]):
            observed = X[mask[:, i] == 1, i]
            if len(observed) > 0:
                mean_X[i] = np.mean(observed)
                std_X[i] = np.std(observed)
                if std_X[i] == 0:
                    std_X[i] = 1.0
        return (mean_X, std_X)

    def fit_transform(self, X):
        """
        Fit and transform in one step.

        Args:
            X: Input data with missing values (numpy array or pandas DataFrame)
                Missing values should be represented as np.nan

        Returns:
            Imputed data (numpy array)
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = np.asarray(X, dtype=np.float64)
        set_seed(self.seed)
        mask = (~np.isnan(X)).astype(np.float32)
        X_filled = np.nan_to_num(X, nan=0.0).astype(np.float32)
        self.input_dim = X_filled.shape[1]
        X_tensor = torch.tensor(X_filled, dtype=torch.float32)
        mask_tensor = torch.tensor(mask, dtype=torch.float32)
        if self.missing_process == 'self_mnar':
            self_mnar_module = SelfMNARMissingProcess(input_dim=self.input_dim)
            self_mnar_module.init_from_data(X_filled, mask, seed=self.seed)
            missing_process_arg = self_mnar_module
        else:
            missing_process_arg = self.missing_process
        self.model = NotMIWAE(input_dim=self.input_dim, latent_dim=self.latent_dim, hidden_dim=self.hidden_dim, n_samples=self.n_samples, missing_process=missing_process_arg, out_dist=self.out_dist).to(self.device)
        train_dataset = TensorDataset(X_tensor, mask_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        trainer = Trainer(self.model, device=self.device, lr=self.lr, original_data_available=False)
        if self.verbose:
            print(f'Training NotMIWAE model on {X.shape[0]} samples with {X.shape[1]} features...')
        if self.verbose:
            trainer.train(train_loader, n_epochs=self.n_epochs)
        else:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                trainer.train(train_loader, n_epochs=self.n_epochs, log_interval=10 ** 9)
        if self.verbose:
            print(f'Imputing missing values with {self.n_impute_samples} samples...')
        X_imputed = impute(self.model, train_dataset, n_samples=self.n_impute_samples, batch_size=self.batch_size, device=self.device, verbose=self.verbose, solver=self.impute_solver)
        return X_imputed
