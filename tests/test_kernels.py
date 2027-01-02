"""The compiled CUDA kernels must give exactly the models of the PyTorch rounds."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from sklearn.datasets import make_classification

import boosticl
from boosticl import BoostICLClassifier

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
MODES = ["default", "single_tree", "fused", "hybrid", "consolidated", "fused_hybrid"]


def _predictions(device="cuda", seed=2**32 - 1):
    # 20k rows: above the row-sampling and quantization thresholds; the seed checks 64-bit salts
    X, y = make_classification(22000, 12, n_informative=6, flip_y=0.2, random_state=0)
    return [BoostICLClassifier(mode=m, device=device, random_state=seed, n_jobs=4).fit(X[:20000], y[:20000])
            .predict_proba(X[20000:]) for m in MODES]


def _main(out):
    from boosticl import kernels
    np.savez(out, *_predictions(), on=kernels.get() is not None)


def test_kernels_match_pytorch(tmp_path):
    res = []
    root = os.path.dirname(os.path.dirname(boosticl.__file__))  # the subprocess must test this same package
    for flag in "10":
        out = tmp_path / f"k{flag}.npz"
        subprocess.run([sys.executable, __file__, str(out)], check=True, env={**os.environ, "BOOSTICL_KERNELS": flag, "PYTHONPATH": root})
        res.append(np.load(out))
    if not res[0]["on"]:
        pytest.skip("kernels cannot be compiled with this PyTorch")
    assert not res[1]["on"]
    for i, m in enumerate(MODES):
        assert np.array_equal(res[0][f"arr_{i}"], res[1][f"arr_{i}"]), m


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_second_gpu():
    a, b, c = (_predictions(d, 0)[0] for d in ("cuda:0", "cuda:1", "cuda:0"))
    assert np.array_equal(a, b) and np.array_equal(a, c)


if __name__ == "__main__":
    _main(sys.argv[1])
