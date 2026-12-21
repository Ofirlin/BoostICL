"""scikit-learn style estimator for BoostICL.

``fit`` grows the boosted oblivious trees on the training rows and stores, per bag, the trees and the training-side
state of the pretrained head. ``predict_proba`` scores new rows from that stored model: no tree is regrown, and a
row's prediction does not depend on which other rows are scored with it.

The head is one small frozen network, shared by every fitted estimator; ``load_network`` returns it.
"""

from __future__ import annotations

import contextlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .encoding import TableEncoder

# The tree learner's settings (S8 backbone, S21 categorical encoding). Binary tables use fewer rounds (S21).
BASE = "T:64,K:4,eta:.2,graph:1,nan_bin:1,es:1,split_rows:16384,cat:tecohf"
LARGE_ROWS, LARGE_ROUNDS = 100_000, 768  # S37 rounds_binary="auto": more rounds above this many training rows
OVR_CELLS = 3e6  # S20c: work budget of one batched one-vs-rest call
TEMPERATURES = np.exp(np.linspace(np.log(0.4), np.log(4.0), 49))
DEFAULT_CHECKPOINT = Path(__file__).parent / "weights" / "head_v2_kumo_kd.pt"

_NETWORKS: dict = {}


def load_network(checkpoint: str | None = None, device: str = "cuda") -> torch.nn.Module:
    """The pretrained head on ``device``, in eval mode. One network per (checkpoint, device) and process.

    The network is frozen and shared: callers never move it or change it. For another device, call again.
    """
    path = str(checkpoint or DEFAULT_CHECKPOINT)
    key = (path, str(torch.device(device)))
    if key not in _NETWORKS:
        from . import s5_model

        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = s5_model.build(ck["arm"])
        net.load_state_dict(ck["model"])
        net.ctx_hash = True  # context rows of a query depend on that query alone (S19d)
        _NETWORKS[key] = net.to(device).eval().requires_grad_(False)
    return _NETWORKS[key]


@contextlib.contextmanager
def _scope(device: str, n_jobs: int | None):
    """Run the library on ``device`` with its float settings, and put every global back afterwards."""
    from . import s7_ta as T

    cuda = torch.backends.cuda
    before = (T.DEV, cuda.cudnn_sdp_enabled(), cuda.matmul.allow_tf32, torch.get_num_threads())
    try:
        T.DEV = device
        cuda.enable_cudnn_sdp(False)
        cuda.matmul.allow_tf32 = True
        if n_jobs:
            torch.set_num_threads(int(n_jobs))
        with torch.no_grad():
            yield
    finally:
        T.DEV = before[0]
        cuda.enable_cudnn_sdp(before[1])
        cuda.matmul.allow_tf32 = before[2]
        if n_jobs:
            torch.set_num_threads(before[3])


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _best_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    rows = np.arange(len(y))
    loss = [-np.log(np.clip(_softmax(logits / t)[rows, y], 1e-15, 1)).mean() for t in TEMPERATURES]
    return float(TEMPERATURES[int(np.argmin(loss))])


def _frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.reset_index(drop=True)
    X = np.asarray(X)
    return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])


class BoostICLClassifier:
    """Binary and multiclass classifier.

    Parameters
    ----------
    n_bags : number of tree bags averaged (1 = fastest; 4 = a little more accurate).
    head : use the pretrained head on top of the trees.
    head_max_rows : above this many training rows the head is skipped (it no longer helps there).
    rounds_binary : boosting rounds for a binary target (multiclass uses the backbone's 64). "auto" (default):
        48 up to 100,000 training rows, 768 above (early stopping still picks the round). 0.2.0 used a fixed 48.
    mid_rounds : with rounds_binary="auto", the round cap between head_max_rows and 100,000 training rows, where the
        head is off and the 48-round cap binds on every large table measured (default 48 = unchanged).
    cycle_rows : split search of a binary target takes a fresh 16,384-row slice of one row permutation each round
        (same cost per round, every row is used over the rounds) instead of one fixed 16,384-row sample. Only
        matters above 16,384 training rows; single-bag fits. Default True since 0.3.0 (0.2.0 behaviour: False).
    joint_leaf : the training-free joint-leaf correction (binary only). It pairs the kept trees, reads a Newton step
        from the trees' out-of-fold residuals in each cell (pair of leaves), and scales it by a step chosen on the
        training rows by leave-one-out. Costs about 1% of fit+predict (at most 8% measured). "auto" (default after the
        0.3.0 release): on exactly where the pretrained head is off (above head_max_rows training rows, or head=False), so a
        binary fit always carries a correction stage on top of the trees. True: on at every size; False: off
        (0.3.0 behaviour). Measured gain above 40k rows: +0.0034/+0.0041 AUC at 40k/100k on 15 fresh large OpenML
        tables (S47); about 0 on TabArena (S46, 4 tables) and BeyondArena (S48, 12 fresh datasets). Ignored for
        multiclass targets (a warning is raised only when it is set to True).
    all_features_upto : on a table with at most this many columns, every tree may split on every feature (default
        0 = off: each tree draws half the features, which cannot model an interaction of two features on a
        two-feature table).
    mvs : split search of a binary target (above 16,384 training rows, single bag) takes 16,384 rows drawn every
        round with probability ~ sqrt(r^2 + h^2) of the current residual r and hessian h (minimum-variance
        sampling, 1/p weights) instead of the cyclic slice (default True since S50; False restores the cyclic slice).
    temperature : softmax temperature of the one-vs-rest logits (multiclass only). "auto" picks it on the
        validation rows given to ``fit``, or on an internal stratified 20% holdout when there are none.
    checkpoint : path of the head's weights (default: the weights shipped with the package).
    device : "cuda", "cpu", ... (default: cuda when available).
    n_jobs : CPU threads during fit and predict (default: leave torch's setting).
    random_state : seed of the bags, the head's context draws and the categorical level order.

    Fit and predict set a module-level device switch while they run, so calls on different devices must not run
    in parallel threads of one process.
    """

    def __init__(self, n_bags=1, head=True, head_max_rows=40000, rounds_binary="auto", temperature="auto",
                 checkpoint=None, device=None, n_jobs=None, random_state=0, cycle_rows=True, joint_leaf="auto",
                 all_features_upto=0, mid_rounds=48, mvs=True):
        self.n_bags = n_bags
        self.head = head
        self.head_max_rows = head_max_rows
        self.rounds_binary = rounds_binary
        self.temperature = temperature
        self.checkpoint = checkpoint
        self.device = device
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.cycle_rows = cycle_rows
        self.joint_leaf = joint_leaf
        self.all_features_upto = all_features_upto
        self.mid_rounds = mid_rounds
        self.mvs = mvs

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in ("n_bags", "head", "head_max_rows", "rounds_binary", "temperature",
                                              "checkpoint", "device", "n_jobs", "random_state", "cycle_rows",
                                              "joint_leaf", "all_features_upto", "mid_rounds", "mvs")}

    def set_params(self, **params):
        for k, v in params.items():
            if k not in self.get_params():
                raise ValueError(f"unknown parameter {k!r}")
            setattr(self, k, v)
        return self

    # ------------------------------------------------------------------------------------------------ fit
    def fit(self, X, y, X_val=None, y_val=None, classes=None):
        """``classes``: the full label set when ``y`` may miss one (default: the labels found in ``y``)."""
        X = _frame(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
        C = len(self.classes_)
        if C < 2:
            raise ValueError("BoostICLClassifier needs at least two classes")
        yi = np.searchsorted(self.classes_, y).astype(np.int64)
        if not np.array_equal(self.classes_[np.clip(yi, 0, C - 1)], y):
            raise ValueError("y holds a label that is not in classes")
        self.device_ = str(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        seed = int(self.random_state or 0)
        n = len(yi)
        use_head = bool(self.head) and not (self.head_max_rows and n > self.head_max_rows)

        if self.joint_leaf == "auto":
            self.joint_leaf_ = C == 2 and not use_head
        else:
            self.joint_leaf_ = C == 2 and bool(self.joint_leaf)
        if C > 2 and self.joint_leaf is True:
            warnings.warn("joint_leaf is implemented for binary targets only; ignored for this multiclass target")
        if C > 2 and self.temperature == "auto" and X_val is None:
            self.temperature_ = self._holdout_temperature(X, y, yi, seed)
        elif C > 2 and self.temperature != "auto":
            self.temperature_ = float(self.temperature)
        else:
            self.temperature_ = 1.0

        self.encoder_ = TableEncoder(seed=seed)
        self.x_train_ = self.encoder_.fit_transform(X)
        self.network_ = load_network(checkpoint=self.checkpoint, device=self.device_) if use_head else None
        from . import s7_ta as T
        from . import s23_state as S23

        spec = f"b={BASE}" + (f",bag:{int(self.n_bags)},bagb:1" if int(self.n_bags) > 1 else "")
        if C == 2 and self.rounds_binary:
            spec += f",T:{self.planned_rounds(n, C)}"
        if C == 2 and self.mvs and int(self.n_bags) == 1:
            spec += ",mvs:1"  # S50: gradient-weighted split rows instead of the cyclic slice
        elif C == 2 and self.cycle_rows and int(self.n_bags) == 1:
            spec += ",sr_cycle:1"
        if self.all_features_upto and X.shape[1] <= int(self.all_features_upto):
            spec += ",colfrac:1"
        _, cfg, cat = T.parse_cfg(spec)
        with _scope(self.device_, self.n_jobs):
            if C == 2:
                self.state_ = S23.fit_state(self.x_train_, self.encoder_.iscat_, yi, cfg, cat, self._models(),
                                            seed0=seed, joint=self.joint_leaf_)
            else:
                self.state_ = S23.fit_state_ovr(self.x_train_, self.encoder_.iscat_, yi, C, cfg, cat,
                                                self._models(), cells=OVR_CELLS, seed0=seed)
        if C > 2 and self.temperature == "auto" and X_val is not None:
            yv = np.searchsorted(self.classes_, np.asarray(y_val)).astype(np.int64)
            self.temperature_ = _best_temperature(self.decision_function(X_val), yv)
        return self

    def planned_rounds(self, n_rows: int, n_classes: int = 2) -> int:
        """Boosting rounds a fit on ``n_rows`` rows runs (for more than two classes: per one-vs-rest class)."""
        if n_classes > 2 or not self.rounds_binary:
            return 64  # the backbone's T in BASE
        if self.rounds_binary != "auto":
            return int(self.rounds_binary)
        if n_rows > LARGE_ROWS:
            return LARGE_ROUNDS
        return int(self.mid_rounds) if self.head_max_rows and n_rows > self.head_max_rows else 48

    def _holdout_temperature(self, X, y, yi, seed):
        """Temperature from a model fitted on 80% of the rows and scored on the other 20% (stratified)."""
        rng = np.random.default_rng(seed)
        hold = np.zeros(len(yi), bool)
        for k in np.unique(yi):
            rows = rng.permutation(np.nonzero(yi == k)[0])
            hold[rows[:int(round(0.2 * len(rows)))]] = True  # a class with fewer than 3 rows stays in the fit part
        if not hold.any() or len(np.unique(yi[~hold])) < 2:
            return 1.0
        part = BoostICLClassifier(**{**self.get_params(), "temperature": 1.0, "joint_leaf": False})
        part.fit(X[~hold], y[~hold], classes=self.classes_)
        return _best_temperature(part.decision_function(X[hold]), yi[hold])

    def _models(self):
        return {"Drank": self.network_} if self.network_ is not None else {}

    # -------------------------------------------------------------------------------------------- predict
    def decision_function(self, X) -> np.ndarray:
        """Logit of the second class [Q] (two classes) or one-vs-rest logits [Q, C]."""
        from . import s23_state as S23

        x_all = np.concatenate([self.x_train_, self.encoder_.transform(_frame(X))])
        with _scope(self.device_, self.n_jobs):
            if self.state_.xtr.device.type != torch.device(self.device_).type:
                self.state_.to(self.device_)  # e.g. unpickled from a CPU copy
            if len(self.classes_) == 2:
                lg = S23.predict_state(self.state_, x_all, self._models())
            else:
                lg = S23.predict_state_ovr(self.state_, x_all, self._models())
            return lg.double().cpu().numpy()

    def predict_proba(self, X) -> np.ndarray:
        lg = self.decision_function(X)
        if len(self.classes_) == 2:
            p = 1 / (1 + np.exp(-np.clip(lg, -30, 30)))
            return np.stack([1 - p, p], 1)
        return _softmax(lg / self.temperature_)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]

    def to(self, device: str):
        """Move the fitted model to ``device`` (the shared network is looked up for it, never moved)."""
        self.device_ = str(device)
        self.state_.to(self.device_)
        if self.network_ is not None:
            self.network_ = load_network(checkpoint=self.checkpoint, device=self.device_)
        return self
