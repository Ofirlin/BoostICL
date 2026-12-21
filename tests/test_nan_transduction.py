"""S22 regression test: train-row bins must not depend on the query rows (NaN binning scheme is train-only)."""
import os, sys, importlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "boosticl"))
import torch


def check(mod):
    S = importlib.import_module(mod)
    g = torch.Generator().manual_seed(0)
    xtr = torch.randn(64, 3, generator=g); xtr[5, 2] = float("nan")  # col 2 has a train NaN, cols 0-1 do not
    q = torch.randn(8, 3, generator=g); qn = q.clone(); qn[0, 0] = float("nan"); qn[1, 2] = float("nan")
    _, z1, b1 = S.quantile_feats(xtr, torch.cat([xtr, q]), 32, True)
    _, z2, b2 = S.quantile_feats(xtr, torch.cat([xtr, qn]), 32, True)
    changed = int((b1[:64] != b2[:64]).sum()) + int((z1[:64] != z2[:64]).sum())
    same_q = bool((b1[66:] == b2[66:]).all())  # untouched queries keep their bins too
    return changed, same_q


if __name__ == "__main__":
    for mod in sys.argv[1:] or ["s7_backbone"]:
        c, s = check(mod)
        print(f"{mod}: train bins/z changed by query NaNs = {c}, other queries unchanged = {s}", flush=True)
    c, s = check("s7_backbone")
    assert c == 0 and s, "train-row binning depends on the query rows"
    print("PASS")
