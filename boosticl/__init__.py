"""BoostICL: GPU-boosted oblivious trees with a small pretrained in-context head.

``from boosticl import BoostICLClassifier``. The other modules of this directory are the research code the
estimator is built on; they also run as flat scripts.
"""

__version__ = "0.4.1+consolidated"
__all__ = ["BoostICLClassifier", "FitTimeExceeded", "__version__", "load_network"]


def __getattr__(name):  # torch is imported on first use, not with the package
    if name in ("BoostICLClassifier", "FitTimeExceeded", "load_network"):
        from . import estimator

        return getattr(estimator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
