# BoostICL

A fast tabular classifier: GPU-boosted oblivious trees plus a small frozen network that corrects the trees' logit
from the training rows that share a query's leaves. Binary and multiclass classification.

**Preprint:** [BoostICL: In-Context Correction of Gradient-Boosted Trees](paper/BoostICL_preprint.pdf) (Doron Cohen and
Ofir Lindenbaum, Bar-Ilan University, 2026). Version 0.4.0 of this package is the code behind the preprint's results
(MVS split sampling, joint-leaf correction on wherever the head is off, the TabArena entry with its `time_limit` check).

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
  bin, frequency and target-statistic encoding of categoricals. Rounds: 48 for a binary target up to 100,000 training
  rows, 768 above (early stopping picks the round); 64 per class for multiclass (one-vs-rest, batched on the GPU,
  softmax temperature picked on validation rows). A boosting round is recorded once as a CUDA graph and replayed.
- **Split sampling (MVS).** Up to 16,384 training rows, every row is used to pick splits. Above that,
  a binary single-bag fit draws 16,384 split rows every round with inclusion probability proportional to
  `sqrt(r^2 + h^2)`, where r is the current residual and h the Hessian. Probabilities are clipped to
  `[0.2 * 16384 / n, 1]`, and the rows get inverse-probability weights capped at 5, used only for split search. Leaf
  values always use all rows, unweighted. `mvs=False` restores the 0.3.0 behaviour (a fresh cyclic 16,384-row slice
  each round). Multiclass fits use at most 16,384 split rows, without MVS.
- **Correction head.** A 400,915-parameter network reads the query's leaves and up to 64 training rows that share
  them, then adds a gated correction to the trees' logit. It is frozen: nothing is trained at fit time. **Above
  40,000 training rows the head is switched off (`head_max_rows`) and the training-free joint-leaf correction takes
  its place (binary targets; see `joint_leaf`).** Gains above that size come from the trees (e.g. MVS) and that
  correction, not from the head.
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
pip install "boosticl @ git+https://github.com/Ofirlin/BoostICL@v0.4.0"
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
| `rounds_binary` | `"auto"` | 48 rounds up to 100,000 rows, 768 above; or an int |
| `head_max_rows` | `40000` | head off above this many training rows |
| `n_bags` | `1` | tree bags averaged (MVS applies to one bag only) |
| `joint_leaf` | `"auto"` | training-free leaf-pair Newton correction (binary), on wherever the head is off (above `head_max_rows`), so a binary fit always has a correction stage; +0.003–0.004 AUC on 15 large fresh OpenML tables, about 0 on TabArena and BeyondArena; `False` = 0.3.0 behaviour |

## TabArena entry

`tabarena_entry/boosticl/` is the TabArena model folder (`tabarena.models.boosticl`); `tabarena_entry/register_local.py <checkout>`
applies the registry edits to a local TabArena checkout.

`time_limit` is handled before the fit. The round count is fixed up front, so the entry compares the time left with an
estimate of the fit time. The estimate is a fixed cost plus a per-round cost that grows with rows × features (and with
classes for one-vs-rest), plus the head's cost on CPU. GPU constants come from RTX 6000 Ada learning curves, CPU
constants from an 8-thread run (within about 2× on CPU). The fit has no loop it could stop, so the estimate is held to
the time left divided by a safety factor: 1.5 on the GPU, 2 on the CPU. Then:

- If the estimate fits, nothing changes.
- If not, a binary fit above 100,000 rows runs with fewer rounds, never fewer than 48.
- Otherwise the entry raises `TimeLimitExceeded`, so AutoGluon skips the model. Multiclass rounds are never cut.

At TabArena's 3,600 s budget nothing is cut. Test (in a TabArena checkout with the folder copied in):
`pytest packages/tabarena/src/tabarena/models/boosticl/tests`.

A multiclass fit with no validation rows and no inherited temperature picks the temperature on a random 20% holdout,
so the entry sets `needs_validation = True` and TabArena never runs it without validation rows.

## Layout

| path | what |
|---|---|
| `boosticl/estimator.py` | `BoostICLClassifier` (the public API) |
| `boosticl/s7_backbone.py` | GPU oblivious-tree boosting, incl. MVS split sampling and the joint-leaf correction |
| `boosticl/s23_state.py`, `s7_ta.py` | fitted-model state and end-to-end predict |
| `boosticl/s5_model.py` | the head |
| `boosticl/s5_prior.py` | the second synthetic task generator used in pretraining (not in the wheel) |
| `boosticl/weights/head_v2_kumo_kd.pt` | the shipped head (Kumo-Tabular-Small distilled) |
| `tabarena_entry/` | TabArena model folder and registration helper |
| `docs/pretrain_pool.json` | manifest of the real-data pretraining pool |
| `tests/` | NaN-transduction and entry `time_limit` tests (`python tests/<file>.py`) |
| `paper/` | the preprint (PDF) |

## Environment

Python 3.10+, `torch>=2.4`, `numpy`, `pandas` (plus `pyarrow` for the bundled tables). Any CUDA GPU with enough memory
for the table works; the 10M-row HIGGS fit peaks at about 20 GB.

## License

Apache License 2.0 (`LICENSE`, `NOTICE`), for the code and the shipped head weights. The head was trained on targets
produced by Kumo-Tabular-Small, whose OpenMDW-1.1 license places no restrictions on outputs; no Kumo weights or code
are included.
