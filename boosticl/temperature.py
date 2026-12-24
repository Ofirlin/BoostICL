"""temperature="pretrained": one softmax temperature per table, predicted by a small pretrained network.

The network reads ten statistics of the fitted one-vs-rest trees (leave-one-out logits of the training rows), so no
validation rows are needed, nothing is fitted on the table and no test row is read. A temperature never changes the
predicted class. Weights: weights/temperature_net.pt.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WEIGHTS = Path(__file__).with_name("weights") / "temperature_net.pt"


@torch.no_grad()
def predicted_temperature(state, y, n_features: int) -> float:
    """``state``: a fitted s23_state.StateOvr with the head on; ``y``: class index of every training row."""
    logits = torch.stack([torch.stack([bag.b for bag in row]).mean(0) for row in state.heads], 1).float()
    dev = logits.device
    y = torch.as_tensor(np.asarray(y), device=dev).long()
    n, C = logits.shape

    def scalar(v):
        return torch.tensor(float(v), device=dev)

    prior = (torch.bincount(y, minlength=C).float() / n).clamp_min(1e-6)
    grid = torch.exp(torch.linspace(np.log(0.4), np.log(6.0), 60)).to(dev)
    best = grid[torch.stack([F.cross_entropy(logits / t, y) for t in grid]).argmin()]
    s = torch.stack([
        scalar(np.log(n)) / 8,
        scalar(np.log(C)) / 2,
        scalar(np.log1p(n_features)) / 4,
        best.log(),  # best temperature of the leave-one-out logits themselves
        F.cross_entropy(logits, y),
        (logits.argmax(1) == y).float().mean(),
        -(prior * prior.log()).sum(),
        scalar(0),  # unused input, zero in training as well
        torch.sigmoid(logits).sum(1).mean() - 1,
        logits.std() / 4,
    ]).clamp(-8, 8)
    w = torch.load(WEIGHTS, map_location=dev, weights_only=True)
    for i in (0, 2, 4):
        s = w[f"net.{i}.weight"] @ s + w[f"net.{i}.bias"]
        if i < 4:
            s = F.gelu(s)
    return float(torch.exp(s[0]))
