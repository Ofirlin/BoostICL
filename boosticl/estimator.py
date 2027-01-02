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
# Fit-time model behind ``estimate_fit_seconds`` / ``fit(time_limit=...)``: seconds ~ FIXED + head + rounds *
# per_round, where a round is one boosting round of one class (one-vs-rest multiclass runs n_classes per round).
# GPU constants: learning curves on an RTX 6000 Ada (1k-10M rows, 7-212 features; within ~1.4x above 100k rows).
# CPU constants: 8 threads on a Xeon host (S52; within ~2x on 3k-150k rows); a CPU round has a ~30 ms floor.
FIT_FIXED_S = 0.5
GPU_ROUND_S, GPU_CELL_S = 4e-4, 4e-10  # per round, per round * row * feature
GPU_HEAD_ROW_S = 2e-6  # head state on the GPU, per training row and class (TabArena fold 0: 44k rows x 170 features, measured/estimate 0.85)
CPU_ROUND_S, CPU_CELL_S = 0.03, 1e-8  # binary: max(round, cell * n * d)
CPU_OVR_ROUND_S, CPU_OVR_CELL_S = 0.02, 1e-7  # multiclass, per class-round: round + cell * n * d
CPU_HEAD_ROW_S = 5e-5  # head state on the CPU, per training row and class
# Mode factors are relative to release 0.4.1, on which the constants above were fitted, and also cover BOOSTICL_KERNELS=0.
FUSED_TIME = 2.2  # mode="fused": fit + predict x1.7 at 1k rows, x0.8 at 100k (x2.0, x1.5 without the kernels), idle RTX 6000 Ada
MODES = ("default", "single_tree", "fused", "hybrid", "consolidated", "fused_hybrid")
SINGLE_TREE_TIME = 2.0  # mode="single_tree": fit + predict time relative to the default (x1.3-x1.9 by size)
FUSED_HYBRID_TIME = 3.0  # mode="fused_hybrid": x2.5 at 1k rows, x1.15 at 100k (x2.7, x2.1 without the kernels)
CONSOLIDATED_TIME = 3.5  # mode="consolidated": fit + predict time relative to the default (x1.7-x4.3 on an RTX 6000 Ada, median x3.2)
SAFETY_GPU, SAFETY_CPU = 2.0, 2.0  # measured/estimate was 0.15-1.5 (GPU, 30 TabArena tables) and ~2x (CPU); a fit cannot stop midway


class FitTimeExceeded(TimeoutError):
    """``fit(time_limit=...)``: the estimated fit time, at the safety margin, exceeds the limit (nothing was fitted)."""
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
        # graph capture and the compiled kernels use the current CUDA device, so make it the requested one
        with torch.cuda.device(device) if str(device).startswith("cuda") else contextlib.nullcontext(), torch.no_grad():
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


def _stratified_holdout(yi, frac, seed):
    """Boolean mask of about ``frac`` of the rows of each class (a class with too few rows stays in the fit part)."""
    rng = np.random.default_rng(seed)
    hold = np.zeros(len(yi), bool)
    for k in np.unique(yi):
        rows = rng.permutation(np.nonzero(yi == k)[0])
        hold[rows[:int(round(frac * len(rows)))]] = True
    return hold


class BoostICLClassifier:
    """Binary and multiclass classifier.

    One configuration at every table size: the trees always feed the pretrained head, and nothing switches on the
    number of training rows unless a parameter below asks for it.

    Parameters
    ----------
    n_bags : number of tree bags averaged (1 = fastest; 4 = a little more accurate).
    head : use the pretrained head on top of the trees.
    head_max_rows : skip the head above this many training rows (default None: never skipped). 0.4.0 used 40,000.
    rounds_binary : most boosting rounds of a binary target (multiclass uses the backbone's 64). Default 768, with
        early stopping. "auto" is the 0.4.0 rule: 48 up to 100,000 training rows, 768 above (``mid_rounds`` between
        head_max_rows and 100,000).
    early_stopping : "val" (default): a binary target stops on the log loss of the validation rows given to ``fit``;
        without them, a stratified 10% of the training rows is held out for it (``holdout_rows_``). The validation
        rows never enter split search or leaf values. Multiclass targets run all their rounds. "loo": stop on the
        leave-one-out log loss of the training rows (the 0.4.0 default). False: no early stopping. The rounds used
        are reported as ``rounds_``.
    mid_rounds : with rounds_binary="auto", the round cap between head_max_rows and 100,000 training rows.
    cycle_rows : split search of a binary target takes a fresh 16,384-row slice of one row permutation each round
        (same cost per round, every row is used over the rounds) instead of one fixed 16,384-row sample. Only
        matters above 16,384 training rows; single-bag fits; ignored while ``mvs`` is on.
    joint_leaf : the training-free joint-leaf correction (binary only), added on top of the head or the trees. It
        pairs the kept trees, reads a Newton step from the trees' out-of-fold residuals in each cell (pair of leaves),
        and scales it by a step chosen on the training rows by leave-one-out. Default False. "auto" is the 0.4.0
        rule: on exactly where the head is off.
    all_features_upto : on a table with at most this many columns, every tree may split on every feature (default
        0 = off: each tree draws half the features, which cannot model an interaction of two features on a
        two-feature table).
    mvs : split search of a binary target (above 16,384 training rows, single bag) takes 16,384 rows drawn every
        round with probability ~ sqrt(r^2 + h^2) of the current residual r and hessian h (minimum-variance
        sampling, 1/p weights) instead of the cyclic slice (default True).
    temperature : how the one-vs-rest logits become class probabilities (multiclass only). A number: softmax of the
        logits at that temperature (default 1.0: plain softmax, nothing is fitted). None: each class's sigmoid,
        normalised to sum to one (as scikit-learn's OneVsRestClassifier). "auto": softmax at a temperature picked on the validation
        rows given to ``fit``, or on an internal stratified 20% holdout (the 0.4.0 default). "pretrained": softmax at
        a temperature that a small pretrained network predicts from the fitted trees' training rows (needs the head;
        no validation rows, no second fit). It changes the probabilities, never the predicted class. The temperature
        used is reported as ``temperature_``.
    mode : "default" (0.4.1) or "consolidated" (opt-in, binary targets only, CUDA only, one bag): three tree
        families (oblivious, asymmetric, k-means/oblique) with the 0.4.1 head and the S70 DualBoostICL head averaged,
        a k-means x leaf correction, and the S74 UnifiedLeafICLv2 head on the first tree family blended in at weight
        0.4 (up to 40,000 fit rows). TabArena binary (30 tables, folds 0-2): AUC +0.0022 over the default, 24 of 30
        tables better; gain mostly at <= 5k rows. About 3.2x the fit + predict time (median, RTX 6000 Ada).
        Multiclass targets use the default path.
        "fused" (opt-in, same restrictions, no rule on the table size): symmetric and asymmetric trees; the 0.4.1
        head with the leaf correction on the mean of both tree margins (weight 0.35) and the UnifiedLeafICLv2
        head on the symmetric margin (weight 0.65). The asymmetric trees stop at 128 rounds. About 2x the default time.
        "single_tree" (opt-in, same restrictions, no rule on the table size): the default trees and head (weight 0.35)
        plus UnifiedLeafICLv3 on the same trees (weight 0.65). Meant for small tables: it gains up to about 5,000
        rows, and loses to the default above about 40,000.
        "hybrid" (opt-in, same restrictions): "consolidated" without the UnifiedLeafICLv2 head.
        "fused_hybrid" (opt-in, same restrictions, no rule on the table size): 0.7 x "fused" + 0.3 x "hybrid" logits,
        the latter without its copy of the 0.4.1 head, sharing the preprocessing and the first two tree families.
        About 2.5x to 3x the default time.
    checkpoint : path of the head's weights (default: the weights shipped with the package).
    device : "cuda", "cpu", ... (default: cuda when available).
    n_jobs : CPU threads during fit and predict (default: leave torch's setting).
    random_state : seed of the bags, the head's context draws and the categorical level order.

    Fit and predict set a module-level device switch while they run, so calls on different devices must not run
    in parallel threads of one process.
    """

    _PARAMS = ("n_bags", "head", "head_max_rows", "rounds_binary", "early_stopping", "temperature", "checkpoint",
               "device", "n_jobs", "random_state", "cycle_rows", "joint_leaf", "all_features_upto", "mid_rounds",
               "mvs", "mode")

    def __init__(self, n_bags=1, head=True, head_max_rows=None, rounds_binary=768, early_stopping="val",
                 temperature=1.0, checkpoint=None, device=None, n_jobs=None, random_state=0, cycle_rows=True,
                 joint_leaf=False, all_features_upto=0, mid_rounds=48, mvs=True, mode="default"):
        self.n_bags = n_bags
        self.head = head
        self.head_max_rows = head_max_rows
        self.rounds_binary = rounds_binary
        self.early_stopping = early_stopping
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
        self.mode = mode

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in self._PARAMS}

    def set_params(self, **params):
        for k, v in params.items():
            if k not in self.get_params():
                raise ValueError(f"unknown parameter {k!r}")
            setattr(self, k, v)
        return self

    # ------------------------------------------------------------------------------------------------ fit
    def _uses_head(self, n_rows: int) -> bool:
        return bool(self.head) and not (self.head_max_rows and n_rows > self.head_max_rows)

    def estimate_fit_seconds(self, n_rows: int, n_features: int, n_classes: int = 2, device: str | None = None) -> float:
        """Expected ``fit`` time in seconds (no safety margin), from the fit-time model above."""
        dev = str(device or self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        n, d = int(n_rows), max(int(n_features), 1)
        per_class = n_classes if n_classes > 2 else 1
        rounds = self.planned_rounds(n, n_classes)
        holdout = n_classes > 2 and self.temperature == "auto"  # the worst case: no validation rows are given
        if dev.startswith("cuda"):
            per_round = per_class * (GPU_ROUND_S + GPU_CELL_S * n * d)
            head = GPU_HEAD_ROW_S * n * per_class
        elif n_classes > 2:
            per_round = per_class * (CPU_OVR_ROUND_S + CPU_OVR_CELL_S * n * d)
            head = CPU_HEAD_ROW_S * n * per_class
        else:
            per_round = max(CPU_ROUND_S, CPU_CELL_S * n * d)
            head = CPU_HEAD_ROW_S * n
        one = rounds * per_round + (head if self._uses_head(n) else 0.0)
        if self.mode in ("consolidated", "hybrid") and n_classes == 2:
            one *= CONSOLIDATED_TIME
        if self.mode in ("single_tree", "fused", "fused_hybrid") and n_classes == 2:
            one *= {"single_tree": SINGLE_TREE_TIME, "fused": FUSED_TIME, "fused_hybrid": FUSED_HYBRID_TIME}[self.mode]
        return FIT_FIXED_S + one * (1.8 if holdout else 1.0)  # the holdout fit runs on 80% of the rows

    def fit(self, X, y, X_val=None, y_val=None, classes=None, time_limit=None):
        """``classes``: the full label set when ``y`` may miss one (default: the labels found in ``y``).
        ``X_val``, ``y_val``: validation rows, used only by early_stopping="val" and temperature="auto".
        ``time_limit``: seconds; raises FitTimeExceeded before fitting when the estimated time, times a safety margin
        (2 on the GPU and the CPU), is larger."""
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
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        consolidated = self.mode in ("consolidated", "hybrid") and C == 2
        fused = self.mode in ("single_tree", "fused", "fused_hybrid") and C == 2
        if (consolidated or fused) and (not self.device_.startswith("cuda") or int(self.n_bags) != 1 or not self.head):
            raise ValueError(f'mode="{self.mode}" needs a CUDA device, n_bags=1 and head=True')
        self.consolidated_ = None
        self.fused_ = None
        n = len(yi)
        if time_limit is not None:
            need = self.estimate_fit_seconds(n, X.shape[1], C, self.device_)
            margin = SAFETY_GPU if self.device_.startswith("cuda") else SAFETY_CPU
            if need * margin > time_limit:
                raise FitTimeExceeded(f"BoostICL is expected to need {need:.1f}s to fit, more than {time_limit:.1f}s "
                                      f"allow at a {margin}x margin")
        seed = int(self.random_state or 0)
        self.holdout_rows_ = 0
        if (self.early_stopping == "val" and C == 2 and (X_val is None or y_val is None or len(X_val) == 0)):
            hold = _stratified_holdout(yi, 0.1, seed)
            if hold.any() and len(np.unique(yi[~hold])) == 2:
                X_val, y_val = X[hold].reset_index(drop=True), y[hold]
                X, y, yi = X[~hold].reset_index(drop=True), y[~hold], yi[~hold]
                n, self.holdout_rows_ = len(yi), int(hold.sum())
        use_head = self._uses_head(n)
        if C > 2 and self.temperature == "pretrained" and not use_head:
            raise ValueError('temperature="pretrained" needs the head (it was trained on fits with the head on)')
        val_es = (self.early_stopping == "val" and C == 2 and X_val is not None and y_val is not None
                  and len(X_val) > 0)

        if self.joint_leaf == "auto":
            self.joint_leaf_ = C == 2 and not use_head
        else:
            self.joint_leaf_ = C == 2 and bool(self.joint_leaf)
        if C > 2 and self.joint_leaf is True:
            warnings.warn("joint_leaf is implemented for binary targets only; ignored for this multiclass target")
        if C > 2 and self.temperature == "auto" and X_val is None:
            self.temperature_ = self._holdout_temperature(X, y, yi, seed)
        elif C > 2 and self.temperature is not None and self.temperature not in ("auto", "pretrained"):
            self.temperature_ = float(self.temperature)
        else:
            self.temperature_ = None if C > 2 and self.temperature is None else 1.0

        self.encoder_ = TableEncoder(seed=seed)
        self.x_train_ = self.encoder_.fit_transform(X)
        if consolidated:
            return self._fit_consolidated(X_val, y_val, yi, n, val_es, seed)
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
        if not self.early_stopping or (self.early_stopping == "val" and not val_es):
            spec += ",es:0"
        if val_es:
            spec += ",keep_all:1"  # the head's trees are spread over the rounds actually used
        _, cfg, cat = T.parse_cfg(spec)
        with _scope(self.device_, self.n_jobs):
            if C == 2:
                self.state_ = None
                yv = None
                x_fit = self.x_train_
                if val_es:
                    yv = (np.searchsorted(self.classes_, np.asarray(y_val)) == 1).astype(np.float32)
                    x_fit = np.concatenate([self.x_train_, self.encoder_.transform(_frame(X_val))])
                if fused:
                    from .fused import Fused, load_head2
                    hyb = None
                    if self.mode == "fused_hybrid":
                        from .consolidated import FastBoostICLS70, load_dual
                        hyb = FastBoostICLS70(head_mode="dual_icl", dual_net=load_dual(self.device_), device=self.device_, seed=seed)
                    if self.mode == "single_tree":
                        model = Fused(self.network_, load_head2(self.device_, 3), "S", "S", correct=False)
                    else:
                        model = Fused(self.network_, load_head2(self.device_), "M", "S", hybrid=hyb,
                                      asym_rounds=128)
                    self.fused_ = model.fit(
                        x_fit, self.encoder_.iscat_, yi, yv, cfg, cat, seed=seed)
                    self.rounds_ = float(self.fused_.st.trees[0].tb)
                    self.temperature_, self.joint_leaf_ = 1.0, False
                    return self
                self.state_ = S23.fit_state(x_fit, self.encoder_.iscat_, yi, cfg, cat, self._models(), yval=yv,
                                            seed0=seed, joint=self.joint_leaf_)
            else:
                self.state_ = S23.fit_state_ovr(self.x_train_, self.encoder_.iscat_, yi, C, cfg, cat,
                                                self._models(), cells=OVR_CELLS, seed0=seed)
        trees = self.state_.trees if C == 2 else [t for row in self.state_.trees for t in row]
        self.rounds_ = float(np.mean([t.tb for t in trees]))
        if C > 2 and self.temperature == "pretrained":
            from .temperature import predicted_temperature
            self.temperature_ = predicted_temperature(self.state_, yi, X.shape[1])
        if C > 2 and self.temperature == "auto" and X_val is not None:
            yv = np.searchsorted(self.classes_, np.asarray(y_val)).astype(np.int64)
            self.temperature_ = _best_temperature(self.decision_function(X_val), yv)
        return self

    def _fit_consolidated(self, X_val, y_val, yi, n, val_es, seed):
        """Opt-in binary path: three tree families + three heads (see ``mode``)."""
        from .consolidated import FastBoostICLS70, load_dual, load_s74

        xv = self.encoder_.transform(_frame(X_val)) if val_es else None
        yv = (np.searchsorted(self.classes_, np.asarray(y_val)) == 1).astype(np.float32) if val_es else None
        self.network_ = None
        self.state_ = None
        self.joint_leaf_ = False
        self.temperature_ = 1.0
        model = FastBoostICLS70(head_mode="hybrid", dual_net=load_dual(self.device_), use_streams=False,
                                device=self.device_, s74_weight=0.4, s74_max_n=40000,
                                s74_net=load_s74(self.device_) if self.mode == "consolidated" else None,
                                seed=seed)
        model.fit_encoded(self.x_train_, self.encoder_.iscat_, yi, xv_np=xv, yv_np=yv,
                          rounds_t1=self.planned_rounds(n, 2))
        self.consolidated_ = model
        self.rounds_ = float(model.rounds_)
        return self

    def planned_rounds(self, n_rows: int, n_classes: int = 2) -> int:
        """Boosting rounds a fit on ``n_rows`` rows runs at most (for more than two classes: per one-vs-rest class)."""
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
        part = BoostICLClassifier(**{**self.get_params(), "temperature": 1.0, "joint_leaf": False,
                                     "early_stopping": "loo" if self.early_stopping == "val" else self.early_stopping})
        part.fit(X[~hold], y[~hold], classes=self.classes_)
        return _best_temperature(part.decision_function(X[hold]), yi[hold])

    def _models(self):
        return {"Drank": self.network_} if self.network_ is not None else {}

    # -------------------------------------------------------------------------------------------- predict
    def decision_function(self, X) -> np.ndarray:
        """Logit of the second class [Q] (two classes) or one-vs-rest logits [Q, C]."""
        from . import s23_state as S23

        if getattr(self, "consolidated_", None) is not None:
            return np.asarray(self.consolidated_.predict_encoded(self.x_train_, self.encoder_.transform(_frame(X))),
                              dtype=np.float64)
        x_all = np.concatenate([self.x_train_, self.encoder_.transform(_frame(X))])
        with _scope(self.device_, self.n_jobs):
            if getattr(self, "fused_", None) is not None:
                return self.fused_.predict(x_all).double().cpu().numpy()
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
        if getattr(self, "temperature_", 1.0) is None:
            p = 1 / (1 + np.exp(-np.clip(lg, -30, 30)))
            return p / p.sum(1, keepdims=True)
        return _softmax(lg / self.temperature_)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]

    def to(self, device: str):
        """Move the fitted model to ``device`` (the shared network is looked up for it, never moved)."""
        if getattr(self, "consolidated_", None) is not None or getattr(self, "fused_", None) is not None:
            if str(torch.device(device)) != str(torch.device(self.device_)):
                raise NotImplementedError(f'a mode="{self.mode}" fit stays on the GPU it was fitted on')
            return self
        self.device_ = str(device)
        self.state_.to(self.device_)
        if self.network_ is not None:
            self.network_ = load_network(checkpoint=self.checkpoint, device=self.device_)
        return self
