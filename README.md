# BoostICL

A fast tabular classifier: GPU-boosted oblivious trees plus a small frozen network that corrects the trees' logit
from the training rows that share a query's leaves. Binary and multiclass classification.

**Preprint:** [BoostICL: In-Context Correction of Gradient-Boosted Trees](paper/BoostICL_preprint.pdf) (Doron Cohen and
Ofir Lindenbaum, Bar-Ilan University, 2026). Version 0.4.0 of this package is the code behind the preprint's results.
Version 0.4.1 runs one configuration at every table size (head always on, binary rounds stopped on validation
rows, plain softmax for multiclass); see [Changes in 0.4.1](#changes-in-041).

```bibtex
@misc{cohen2026boosticl,
  title  = {{BoostICL}: In-Context Correction of Gradient-Boosted Trees},
  author = {Cohen, Doron and Lindenbaum, Ofir},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/Ofirlin/BoostICL}
}
```

## How it works

- **Trees.** Oblivious trees of depth 6, K=4 trees per round, learning rate 0.2, 32 quantile bins plus a missing-value
  bin, frequency and target-statistic encoding of categoricals. Rounds: up to 768 for a binary target, stopped on the
  log loss of validation rows (or of a 10% holdout), and 64 per class for multiclass (one-vs-rest, batched on the
  GPU), at every table size. Multiclass probabilities are the plain softmax of the one-vs-rest logits. A boosting round is recorded once as a CUDA graph and replayed.
- **Split sampling (MVS).** Up to 16,384 training rows, every row is used to pick splits. Above that,
  a binary single-bag fit draws 16,384 split rows every round with inclusion probability proportional to
  `sqrt(r^2 + h^2)`, where r is the current residual and h the Hessian. Probabilities are clipped to
  `[0.2 * 16384 / n, 1]`, and the rows get inverse-probability weights capped at 5, used only for split search. Leaf
  values always use all rows, unweighted. `mvs=False` restores the 0.3.0 behaviour (a fresh cyclic 16,384-row slice
  each round). Multiclass fits use at most 16,384 split rows, without MVS.
- **Correction head.** A 400,915-parameter network reads the query's leaves and up to 64 training rows that share
  them, then adds a gated correction to the trees' logit. It is frozen: nothing is trained at fit time. The head
  runs at every table size (0.4.0 switched it off above 40,000 training rows).
- **Prediction.** A fit stores the trees, the encoders and the head's training-side state. A row's prediction does
  not depend on the other rows scored with it, and repeated `predict_proba` calls are cheap.

## Pretraining and distillation of the head

The shipped weights are `boosticl/weights/head_v2_kumo_kd.pt`
(sha256 `be00f219ad1bf5d02fa6ab277f666b87800cd249eb48316495ae2d2f3a71dae4`).

- **Tasks.** 58,247 binary tasks with cached fitted trees. Training sizes are log-uniform in 256–8,192, with 256 queries
  per task. Sources:
  - a binarized structural causal prior;
  - a second synthetic generator: linear, oblique, smooth, rotated-manifold and local-interaction functions, with
    categoricals and missing values (`boosticl/s5_prior.py`);
  - real OpenML tables.
- **Real-data pool.** 141 OpenML datasets: 122 training, 19 held out for validation. The manifest is
  `docs/pretrain_pool.json`. For each dataset it gives the OpenML id, name, rows, features, sha256 of content and
  parquet, and split.
  - The pool was first screened against a protected development list that contains all 38 TabArena classification
    datasets (OpenML id, normalized name, family substring, content hash, rows × features). The rule and the
    excluded ids and names are recorded in the manifest.
  - Before training the shipped head, we also removed every pool table that shares records with a TabArena or
    BeyondArena classification dataset. Matching compared rows on shared columns, including numeric columns rescaled
    by powers of ten. This removed 18 training tables (1,753 of the original 60,000 tasks). One validation table also
    matched; validation tasks do not affect the weights. The 19 tables are flagged `"overlap_removed": true` in the
    manifest and listed under `overlap_removed_ids`.
- **Distillation.** The target is the class probability of Kumo-Tabular-Small given the task's labeled training rows
  (binary cross-entropy on the logit), plus a pairwise ranking loss on the true labels with weight 0.1. Training ran
  AdamW for 30,000 steps with 8 tasks per step, lr 1e-3 with cosine decay and weight decay 1e-4. Validation used 128
  synthetic and 36 real held-out tasks.
- **Teacher checkpoint.**

  | | |
  |---|---|
  | Repository | Hugging Face `nvidia/Kumo-Tabular` |
  | Revision | ref `v1.0.1`, commit `3c3e10bbdb590ace29e7026847f92db3c603096d` |
  | File | `small/classifier.pt`, 109,936,978 bytes |
  | sha256 | `1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617` |
  | License | OpenMDW License Agreement v1.1 (© 2026 NVIDIA Corporation & Affiliates) |

  The teacher was used only to produce training targets. No Kumo weights or Kumo code ship in this package, and
  BoostICL never calls Kumo at fit or predict time. OpenMDW-1.1 places no restrictions on outputs of the model
  materials.

This repository contains the inference package, the shipped weights and the second synthetic generator
(`boosticl/s5_prior.py`). The pretraining scripts are not part of this release.

## Install and use

```bash
pip install "boosticl @ git+https://github.com/Ofirlin/BoostICL@v0.4.1"
```

or, from a clone, `pip install -e .`

```python
from boosticl import BoostICLClassifier

clf = BoostICLClassifier()            # one bag of trees + the pretrained head; MVS on; weights ship in the package
clf.fit(X_train, y_train)             # pandas DataFrame; category/object/bool columns are treated as categorical
proba = clf.predict_proba(X_test)     # columns follow clf.classes_
```

A CUDA GPU is the intended device; `device="cpu"` works and is much slower. Main parameters (full list in the
`BoostICLClassifier` docstring):

| parameter | default | meaning |
|---|---|---|
| `mvs` | `True` | gradient-weighted split rows above 16,384 rows (binary, one bag) |
| `rounds_binary` | `768` | most boosting rounds for a binary target (`"auto"` = 0.4.0: 48, or 768 above 100,000 rows) |
| `early_stopping` | `"val"` | binary: stop on the log loss of `X_val`, `y_val` passed to `fit`, or of a stratified 10% of the training rows when none are passed; `"loo"`: leave-one-out log loss; `False`: every round |
| `head_max_rows` | `None` | head off above this many training rows (`None` = always on; 0.4.0 used 40,000) |
| `temperature` | `1.0` | multiclass: a number = softmax of the one-vs-rest logits at that temperature; `None` = normalised one-vs-rest sigmoids; `"auto"` = 0.4.0 (fitted on validation rows); `"pretrained"` = predicted per table, see below |
| `n_bags` | `1` | tree bags averaged (MVS applies to one bag only) |
| `joint_leaf` | `False` | training-free leaf-pair Newton correction (binary); `"auto"` = 0.4.0 (on wherever the head is off) |
| `mode` | `"default"` | `"single_tree"`, `"fused"`, `"hybrid"`, `"consolidated"` or `"fused_hybrid"` = slower, more accurate binary models, see below |

Pass validation rows when you have them (`fit(X, y, X_val=..., y_val=...)`): the binary rounds stop on them and all
training rows are fitted. `rounds_` reports the rounds used; to refit on all rows, pass
`rounds_binary=round(m.rounds_), early_stopping=False`.

### Optional: better calibrated multiclass probabilities

The default multiclass probabilities tend to be overconfident. `BoostICLClassifier(temperature="pretrained")` sets one
softmax temperature per table with a small pretrained network that reads statistics of the training rows. It needs no
validation rows and no second fit. It is off by default, needs the head, has no effect on binary targets, and never
changes the predicted class. It was added after the `v0.4.1` tag, so install from `main` to use it.

Log loss on the 8 multiclass TabArena tables (folds 0 to 2, mean over tables; the network was trained on 37 other real
tables, all listed in `docs/pretrain_pool.json`, and 8,021 synthetic ones):

| probabilities | log loss | after a temperature fitted post hoc |
|---|---|---|
| `temperature=1.0` (default) | 0.338 | 0.270 |
| `temperature="pretrained"` | 0.273 | 0.269 |

If your pipeline already calibrates the probabilities, as TabArena 0.2 does, expect no gain.

### Optional: fused binary model (no size rule)

`BoostICLClassifier(mode="fused")` runs the same model at every table size. It fits two tree families on a binary
target, the default oblivious trees and asymmetric depth-6 trees, and blends two pretrained in-context heads over them:
the default head with a training-free leaf correction (weight 0.35) and `UnifiedLeafICLv2` (weight 0.65), which is run
on the oblivious trees. The asymmetric trees stop at 128 rounds. It needs a CUDA GPU, one bag and the head; multiclass targets
use the default path. It is on this branch only, not in a release, and the default model is unchanged.

| | AUC vs default | tables better / worse |
|---|---|---|
| 11 other public tables, 1k to 100k rows, 3 seeds | +0.0022 [+0.0013, +0.0032] | 11 / 0 |
| TabArena binary, 30 tables, folds 0 to 2 | +0.0018 [+0.0010, +0.0027] | 24 / 6 |

Brackets are 95% bootstrap intervals over tables. The arrangement of trees and heads was chosen on a separate
development pool of 18 tables, but the 0.65 weight was first chosen on TabArena, so the 11 other tables are the cleaner
evidence. The gain is largest on small tables (+0.0075 at 1,000 rows) and gone at 100,000 rows (-0.0002). Accuracy is
close to `mode="consolidated"`, which is better at 1,000 rows. Times are under "Compiled GPU
kernels" below.

### Optional: a slower, more accurate binary model

`BoostICLClassifier(mode="consolidated")` fits three tree families on a binary target: the default oblivious trees,
asymmetric depth-6 trees, and trees on k-means/oblique features. It averages two in-context heads over them (the
default head and a second pretrained head, `DualBoostICL`), adds a training-free k-means x leaf correction, and blends
in a third pretrained head (`UnifiedLeafICLv2`, weight 0.4, used up to 40,000 training rows). It needs a CUDA GPU, one
bag and the head; multiclass targets use the default path. It is on this branch only, not in a release.

| | AUC vs default | tables better / worse |
|---|---|---|
| TabArena binary, 30 tables, folds 0 to 2 | +0.0022 [+0.0012, +0.0032] | 24 / 6 |
| 11 other public tables, 1k to 100k rows, 3 seeds | +0.0026 [+0.0016, +0.0038] | 11 / 0 |

Brackets are 95% bootstrap intervals over tables. The blend weight was chosen on a separate development pool of 18
tables. The gain is largest on small tables (TabArena: +0.0034 under 5,000 rows, +0.0008 above 40,000).

Times are under "Compiled GPU kernels" below.

### Optional: `hybrid` and `fused_hybrid`

`mode="hybrid"` is `"consolidated"` without its `UnifiedLeafICLv2` head. `mode="fused_hybrid"` averages the logits of
`"fused"` (weight 0.7) and `"hybrid"` (0.3) in one model that shares the preprocessing and two tree families, with no
rule on the table size. Its `"hybrid"` part leaves out the second copy of the default head. Both have the same
restrictions as `"fused"`.

On the 11 other public tables `"fused_hybrid"` gains +0.0031 AUC over the default [+0.0020, +0.0043], 11 tables better
and none worse; at 100,000 rows it is level with the default (-0.0001). The 0.3 weight was chosen on the development
pool. These 11 tables have been used to judge several earlier variants, so read the figure as slightly optimistic. On
the 30 binary TabArena tables (folds 0 to 2) it gains +0.0022 [+0.0013, +0.0033], 25 better and 5 worse; `"hybrid"` alone
gains +0.0015 [+0.0005, +0.0026] there, 22 better and 8 worse. Times are
under "Compiled GPU kernels" below.

### Optional: `single_tree`, for small tables

`mode="single_tree"` keeps the default's one tree family and blends the default head (weight 0.35) with a later
pretrained head, `UnifiedLeafICLv3` (weight 0.65). It is the cheapest of the optional modes and has the same
restrictions as `"fused"`. Use it for small tables only. There is no rule on the table size, so above about 40,000 rows
it is worse than the default. On the 11 other public tables, 3 seeds:

| training rows | 1,000 | 5,000 | 10,000 | 40,000 | 100,000 | mean |
|---|---|---|---|---|---|---|
| AUC vs default | +0.0068 | +0.0023 | +0.0003 | -0.0008 | -0.0016 | +0.0014 [+0.0007, +0.0022] |

On the 30 binary TabArena tables it gains +0.0015, 23 better and 7 worse. Times are under "Compiled GPU
kernels" below.

### Compiled GPU kernels

On a CUDA GPU the binary tree fits run in small CUDA kernels (`boosticl/kernels.py`) that PyTorch's bundled compiler
builds on first use (2 to 3 seconds the first time on a machine, under 0.5 seconds per process afterwards). They give
bit-identical models to the PyTorch code. Prediction, CPU fits and most of a multiclass fit don't use
them. The kernels rely on private PyTorch functions; if those are missing, the PyTorch code runs instead.
`BOOSTICL_KERNELS=0` turns them off.

Fit plus predict time on an idle RTX 6000 Ada, best over two passes in opposite order. "This version" is the default
mode with the kernels, which is itself faster than release 0.4.1. The TabArena columns are the median over 30 binary
tables (fold 0, 8-fold bagging); the last two are averages over 18 development tables at 1,000 to 100,000 rows with
20,000 rows predicted, where prediction is a large part of the time.

| mode | TabArena, vs 0.4.1 | TabArena, vs this version's default | single fit, vs 0.4.1 | single fit, vs this version's default |
|---|---|---|---|---|
| default | 0.67x | 1x | 0.67x | 1x |
| `single_tree` | 1.04x | 1.53x | 1.11x | 1.65x |
| `fused` | 1.33x | 2.01x | 1.19x | 1.77x |
| `hybrid` | 1.97x | 2.77x | 1.64x | 2.43x |
| `fused_hybrid` | 2.03x | 2.97x | 1.70x | 2.53x |
| `consolidated` | 2.27x | 3.28x | 1.90x | 2.83x |

The kernels help most on large tables: the default takes 0.50x the time of 0.4.1 at 100,000 rows and 0.90x at 1,000.

## Changes in 0.4.1

0.4.1 drops 0.4.0's size rules, so one configuration runs at every table size.

| | 0.4.0 | 0.4.1 |
|---|---|---|
| head | off above 40,000 training rows | on at every size |
| binary rounds | 48, or 768 above 100,000 rows | up to 768 |
| early stopping | leave-one-out log loss | log loss of the validation rows (binary) |
| joint-leaf correction | on where the head is off | off |
| multiclass probabilities | softmax with a temperature fitted on validation rows | softmax (temperature 1, nothing fitted) |
| `fit(time_limit=...)` | not read | checked against an estimate before fitting |

Effect on TabArena classification tables (folds 0 to 2, through the TabArena entry; these tables were seen during
development, so treat the numbers as a regression check, not a held-out result):

- Binary, 30 tables: early stopping on the validation rows with up to 768 rounds lowers the mean error by 0.0014
  against 48 rounds without early stopping (better on 19 tables) and lowers the total fit time (176 s against 194 s).
- Multiclass, 8 tables: plain softmax. TabArena 0.2 fits one post-hoc temperature on out-of-fold predictions, which
  replaces the temperature 0.4.0 fitted on validation rows.
- Classification board (73 methods, improvability): 48th, against 51st for 0.4.0.

The 0.4.0 behaviour is still available through the parameters above (`rounds_binary="auto"`, `head_max_rows=40000`,
`early_stopping="loo"`, `joint_leaf="auto"`, `temperature="auto"`).

## TabArena entry

`tabarena_entry/boosticl/` is the TabArena model folder (`tabarena.models.boosticl`); `tabarena_entry/register_local.py <checkout>`
applies the registry edits to a local TabArena checkout.

The entry calls `BoostICLClassifier().fit(X, y, X_val=..., y_val=..., time_limit=...)` with the package defaults;
there is no other configuration. A binary fit stops its rounds on TabArena's validation rows, and the refit on all rows
reuses that round count. `fit(time_limit=...)` compares the budget with an estimate of the fit time at the full 768
rounds (a fixed cost, a per-round cost that grows with rows × features and with classes, and the head's cost per
training row) times a margin of 2, and raises `boosticl.FitTimeExceeded` before fitting when it does not fit; the entry
turns that into AutoGluon's `TimeLimitExceeded`, so the model is skipped. Nothing is cut or changed to fit a budget.
Tests: `tests/test_one_model.py` here, and in a TabArena checkout with the folder copied in,
`pytest packages/tabarena/src/tabarena/models/boosticl/tests`.

## Layout

| path | what |
|---|---|
| `boosticl/estimator.py` | `BoostICLClassifier` (the public API) |
| `boosticl/s7_backbone.py` | GPU oblivious-tree boosting, incl. MVS split sampling and the joint-leaf correction |
| `boosticl/s23_state.py`, `s7_ta.py` | fitted-model state and end-to-end predict |
| `boosticl/s5_model.py` | the head |
| `boosticl/s5_prior.py` | the second synthetic task generator used in pretraining (not in the wheel) |
| `boosticl/weights/head_v2_kumo_kd.pt` | the shipped head (Kumo-Tabular-Small distilled) |
| `boosticl/fused.py`, `asym_trees.py`, `leaf_correction.py` | `mode="fused"` and `"single_tree"` (also use `unified_leaf_icl_v2.py` and `unified_leaf_icl_v3.py`) |
| `boosticl/consolidated.py`, `s70_engines.py`, `s70_dual_icl.py`, `unified_leaf_icl_v2.py` | `mode="consolidated"`, `"hybrid"`, `"fused_hybrid"` (extra tree families and heads) |
| `boosticl/weights/dual_icl_v1.pt`, `unified_leaf_icl_v2_stage2.pt` | their extra pretrained heads |
| `boosticl/weights/unified_leaf_icl_v3_nca.pt` | the extra pretrained head of `mode="single_tree"` |
| `tabarena_entry/` | TabArena model folder and registration helper |
| `docs/pretrain_pool.json` | manifest of the real-data pretraining pool |
| `tests/` | NaN-transduction and one-configuration tests |
| `paper/` | the preprint (PDF) |

## Environment

Python 3.10+, `torch>=2.4`, `numpy`, `pandas` (plus `pyarrow` for the bundled tables). Any CUDA GPU with enough memory
for the table works; the 10M-row HIGGS fit peaks at about 20 GB.

## License

Apache License 2.0 (`LICENSE`, `NOTICE`), for the code and the shipped head weights. The head was trained on targets
produced by Kumo-Tabular-Small, whose OpenMDW-1.1 license places no restrictions on outputs; no Kumo weights or code
are included.
