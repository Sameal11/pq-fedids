"""
check_env.py - Phase 1 verification.

Checks that:
  1. Python is 3.11 or newer,
  2. every required library imports and reports its version,
  3. the pq_fedids package is importable (pip install -e . worked),
  4. the official folders exist,
  5. the Hydra config loads,
  6. seeding is reproducible,
  7. PyTorch can run a tiny forward/backward pass.

Run from the project root:   python scripts/check_env.py
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
failures: list[str] = []


def ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    failures.append(msg)


print("\n1. Python version")
v = sys.version_info
if (v.major, v.minor) >= (3, 11):
    ok(f"Python {v.major}.{v.minor}.{v.micro}")
else:
    fail(f"Python {v.major}.{v.minor} found; 3.11+ required")

print("\n2. Libraries")
LIBS = {  # import name -> pip name
    "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
    "sklearn": "scikit-learn", "xgboost": "xgboost", "torch": "torch",
    "matplotlib": "matplotlib", "seaborn": "seaborn", "yaml": "pyyaml",
    "hydra": "hydra-core", "pytest": "pytest", "tqdm": "tqdm",
    "flwr": "flwr[simulation]",
}
for mod, pip_name in LIBS.items():
    try:
        m = importlib.import_module(mod)
        ok(f"{pip_name:<18} {getattr(m, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001 - report any import problem
        fail(f"{pip_name:<18} not importable ({e.__class__.__name__}: {e}). "
             f"Fix: pip install {pip_name}")

print("\n3. Project package")
try:
    import pq_fedids  # noqa: F401
    from pq_fedids.utils.seed import set_seed
    ok(f"pq_fedids imported from {Path(pq_fedids.__file__).parent}")
except ImportError as e:
    set_seed = None
    fail(f"pq_fedids not importable ({e}). Fix: run 'pip install -e .' in the project root")

print("\n4. Folder structure")
for folder in ["data/raw", "data/interim", "data/processed", "configs",
               "src/pq_fedids/data", "src/pq_fedids/models",
               "src/pq_fedids/evaluation", "scripts", "tests", "results"]:
    (ok if (ROOT / folder).is_dir() else fail)(folder)

print("\n5. Config")
try:
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="default")
    ok(f"default.yaml loaded: data={cfg.data.name}, model={cfg.model.name}, seed={cfg.seed}")
except Exception as e:  # noqa: BLE001
    fail(f"config could not be loaded ({e})")

print("\n6. Reproducibility and PyTorch")
try:
    import numpy as np
    import torch
    if set_seed is None:
        raise RuntimeError("set_seed unavailable (see step 3)")
    set_seed(42); a = (np.random.rand(3), torch.rand(3))
    set_seed(42); b = (np.random.rand(3), torch.rand(3))
    if np.allclose(a[0], b[0]) and torch.equal(a[1], b[1]):
        ok("same seed gives the same random numbers")
    else:
        fail("seeding is not reproducible")

    net = torch.nn.Sequential(torch.nn.Linear(10, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    loss = torch.nn.functional.cross_entropy(net(torch.randn(4, 10)), torch.tensor([0, 1, 0, 1]))
    loss.backward()
    weights = [p.detach().cpu().numpy() for p in net.state_dict().values()]
    ok(f"forward/backward pass works; weights export as {len(weights)} NumPy arrays "
       f"(the format Person B's Flower client needs)")
    ok(f"device available: {'cuda' if torch.cuda.is_available() else 'cpu'}")
except Exception as e:  # noqa: BLE001
    fail(f"PyTorch check failed ({e})")

print("\n" + "=" * 60)
if failures:
    print(f"PHASE 1 NOT READY - {len(failures)} problem(s). Fix the [FAIL] lines above.")
    sys.exit(1)
print("PHASE 1 COMPLETE - environment and structure are ready.")
