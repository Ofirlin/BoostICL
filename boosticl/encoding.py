"""Table -> float32 matrix, fitted on the training rows and applied to query rows on their own.

Numeric columns pass through (missing = NaN). A categorical column (string / object / category / bool) becomes
integer level codes, -1 for a missing value. The codes follow one fixed random order of the levels seen in training
(S19c ``rperm1``: a seeded permutation of the frequency ranking), so the model does not depend on level names or on
the order of the levels in the input. Every level that training did not see shares one extra code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _is_categorical(dtype) -> bool:
    return not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)


class TableEncoder:
    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        self.columns_ = list(X.columns)
        self.iscat_ = np.array([_is_categorical(X[c].dtype) for c in self.columns_], dtype=bool)
        self.levels_ = {}  # column position -> (categories, rank table [len(categories) + 1])
        cols = []
        for j, c in enumerate(self.columns_):
            s = X[c]
            if not self.iscat_[j]:
                cols.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan))
                continue
            cat = s.astype("category").cat
            codes = cat.codes.to_numpy().astype(np.int64)
            ok = codes >= 0
            lv, fi, cnt = np.unique(codes[ok], return_index=True, return_counts=True)
            fi = np.nonzero(ok)[0][fi]  # first training row of each level
            by_freq = np.lexsort((fi, -cnt))  # most frequent first, ties by first appearance
            order = by_freq[np.random.default_rng(1000 + self.seed).permutation(len(lv))]
            rank = np.full(len(cat.categories) + 1, len(lv), dtype=np.int64)  # unseen in training -> one shared code
            rank[lv[order]] = np.arange(len(lv))
            self.levels_[j] = (cat.categories, rank)
            cols.append(np.where(ok, rank[np.clip(codes, 0, None)], -1).astype(np.float32))
        return np.stack(cols, 1) if cols else np.zeros((len(X), 0), np.float32)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.columns_:
            X = X[self.columns_]
        cols = []
        for j, c in enumerate(self.columns_):
            s = X[c]
            if not self.iscat_[j]:
                cols.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan))
                continue
            categories, rank = self.levels_[j]
            codes = np.asarray(pd.Categorical(s, categories=categories).codes, dtype=np.int64)
            missing = s.isna().to_numpy()
            codes = np.where((codes < 0) & ~missing, len(categories), codes)  # a level outside the fitted list
            cols.append(np.where(codes >= 0, rank[np.clip(codes, 0, None)], -1).astype(np.float32))
        return np.stack(cols, 1) if cols else np.zeros((len(X), 0), np.float32)
