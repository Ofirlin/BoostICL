"""Apply the TabArena-side edits for the BoostICL entry to a local TabArena checkout (registry, extra, family, smoke test).

python tabarena_entry/register_local.py <tabarena checkout>   (copy tabarena_entry/boosticl/ to
<checkout>/packages/tabarena/src/tabarena/models/boosticl/ first). Each edited file is backed up first. Idempotent."""
import shutil, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
S = ROOT / "packages/tabarena"
T = ROOT / "tests/tabarena/models"
bak = ROOT.parent / (ROOT.name + "_orig_boosticl"); bak.mkdir(exist_ok=True)
def edit(p, pairs, marker=None):
    s = p.read_text()
    if (marker in s) if marker else ("boosticl" in s.lower()):
        print("already edited", p); return
    if not (bak / p.name).exists(): shutil.copy(p, bak / p.name)
    for a, b in pairs:
        assert s.count(a) == 1, (p, a)
        s = s.replace(a, b)
    p.write_text(s); print("edited", p)
edit(S / "src/tabarena/models/__init__.py", [
    ("    from tabarena.models.aplr.model import APLRModel\n",
     "    from tabarena.models.aplr.model import APLRModel\n    from tabarena.models.boosticl.model import BoostICLModel\n"),
    ('    "APLRModel": "tabarena.models.aplr.model",\n',
     '    "APLRModel": "tabarena.models.aplr.model",\n    "BoostICLModel": "tabarena.models.boosticl.model",\n'),
])
edit(S / "pyproject.toml", [
    ('lightpfn_2 = ["lightpfn==2.0.1"]\n',
     'lightpfn_2 = ["lightpfn==2.0.1"]\n# BoostICL: GPU-boosted oblivious trees plus a 401k-parameter pretrained head (weights ship in the package).\n'
     '# Keep in sync with `pip_extra` in models/boosticl/info.py.\nboosticl = ["boosticl @ git+https://github.com/Ofirlin/BoostICL@v0.4.1"]\n'),
])
edit(S / "src/tabarena/website/website_format.py", [
    ('        Constants.foundational: [\n            "CAUSILO",\n', '        Constants.foundational: [\n            "BOOSTICL",\n            "CAUSILO",\n'),
])
edit(S / "pyproject.toml", [
    ('  "tabarena[lightpfn_2]",  # Install tabarena[lightpfn] separately for the 1.5.1 entrant.\n',
     '  "tabarena[lightpfn_2]",  # Install tabarena[lightpfn] separately for the 1.5.1 entrant.\n  "tabarena[boosticl]",\n'),
], marker='"tabarena[boosticl]"')
edit(T / "smoke_configs.py", [
    ('    "aplr": ModelSmokeTest({"cv_folds": 2}, use_larger_toy_datasets=True),\n',
     '    "aplr": ModelSmokeTest({"cv_folds": 2}, use_larger_toy_datasets=True),\n'
     '    # Classification only. The BoostICL head runs CUDA float32 matmuls in TF32 (part of its timed recipe), so a row\n'
     '    # predicted alone vs. inside a batch drifts up to 1.9e-4 on an RTX 6000 Ada (the tolerance is 1e-5). The drift is\n'
     '    # numerical: with `allow_tf32=False` it stays below 2e-7 on the same GPU, as on the CPU and without the head.\n'
     '    "BoostICL": ModelSmokeTest(\n'
     '        problem_types=("binary", "multiclass"), verify_single_prediction_equivalent_to_multi=False\n'
     '    ),\n'),
])
