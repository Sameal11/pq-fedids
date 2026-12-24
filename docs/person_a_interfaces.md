# Person A interfaces: data and models

**For:** Person B (federated learning and attacks)
**From:** Person A (data and models)
**Code version:** branch `person-a`, `90be02c` (Phase 8: MLP and 1D-CNN in `build_model`; XGBoost baseline centralized only), 2026-12-24

| Interface | Status |
|---|---|
| `load_partitions(cfg)`, including `data=dummy` | Completed and tested |
| `build_model(cfg)` with `model=mlp` (default) or `model=cnn1d` | Completed and tested (MLP Phase 5, 1D-CNN Phase 8) |
| `get_weights(model)` / `set_weights(model, weights)` | Completed and tested |
| `build_loss(cfg, class_weights)` | Completed and tested |
| `local_class_weights(y, num_classes, max_weight)` | Completed and tested |
| `evaluate(model, X, y)` | Completed and tested (Phase 6); result plots follow in Phase 10 |
| `model=xgboost` | Centralized baseline only (Phase 7). **Not** available from `build_model`, see Section 4 |
| `model=autoencoder` | Pending (Phase 9) |

The signatures above are the contract agreed in guide Section 13. They will not change without telling you.

---

## 1. Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e .
```

- **Dummy data needs nothing else.** It's generated in memory, so you can start right away.
- **Real UNSW-NB15:** put the official CSVs in `data/raw/unsw_nb15/`, then run `python scripts/preprocess.py data=unsw_nb15`. `load_partitions` builds a client partition the first time it's asked for one and saves it. To build all six at once, run `python scripts/make_partitions.py data=unsw_nb15`.

## 2. Config keys you will use

All of these are normal Hydra overrides, for example `python your_script.py data=dummy partition.strategy=dirichlet`.

| Key | Values | Default |
|---|---|---|
| `data` | `unsw_nb15`, `dummy` | `unsw_nb15` |
| `data.task` | `binary` (2 classes), `multiclass` (10 attack categories) | `binary` |
| `partition.strategy` | `iid`, `dirichlet`, `domain`, `quantity` | `iid` |
| `partition.num_clients` | any number ≥ 1. **`domain` always has 5** (one per service group) | 5 |
| `partition.dirichlet_alpha` | 0.1 (very skewed), 0.5, 10 (close to IID) | 0.5 |
| `seed` | int | 42 |
| `model` | `mlp`, `cnn1d` (`xgboost` is centralized only, not for FL) | `mlp` |
| `model.loss.name` | `cross_entropy`, `focal` | `cross_entropy` |
| `model.loss.use_class_weights` | per task, or one `true`/`false` for both tasks | binary `true`, **multiclass `false`** (see Section 6) |
| `model.loss.max_class_weight` | a number > 0, or `null` for no cap (only used when weights are on) | 50 |

These settings are less often needed and live in `configs/data/<name>.yaml` under `partition:`: `min_client_size` (1,000 for real data, 100 for dummy), `local_val_size` (0.1) and `quantity_alpha` (0.5).

To get a `cfg` outside a `@hydra.main` script:

```python
from hydra import compose, initialize_config_dir
from pq_fedids.data.loader import PROJECT_ROOT

with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
    cfg = compose("default", overrides=["data=dummy", "partition.strategy=iid"])
```

## 3. `load_partitions(cfg)`

```python
from pq_fedids.data.loader import load_partitions

clients, (X_test, y_test), meta = load_partitions(cfg)
for X_train, y_train, X_val, y_val in clients:     # one ClientData per client
    ...
```

| Item | Type | Notes |
|---|---|---|
| `clients` | `list[ClientData]` | `ClientData(X_train, y_train, X_val, y_val)` is a named tuple: use `c.X_train` or unpack it |
| `X_*` | `np.ndarray`, float32, shape `(n, input_dim)` | already scaled and one-hot encoded; feed it to the model as is |
| `y_*` | `np.ndarray`, int64, shape `(n,)` | class indices into `meta["classes"]` |
| `X_test, y_test` | the **global test set** | for server-side or global evaluation only; **never train on it** |
| `meta` | `dict` | see below |

**Guaranteed by tests** (`tests/test_partition.py`):
- **No overlap between clients:** no training row is in two clients.
- **Full coverage:** every training row is used by some client.
- **No test leakage:** no test row is in any client.
- **Local splits:** each client's local train and val don't overlap.
- **Reproducible:** the same seed gives the same partition. On real data the index plan is saved to `data/processed/unsw_nb15/partitions/<tag>_k<clients>_seed<seed>.npz` and reused. If the processed data changes, the plan is rebuilt instead of silently reused.

**Real data sizes:**
- **Data split:** 110,353 training rows across the clients, and a global test set of 30,513 rows.
- **Model inputs:** `input_dim` is 65.
- **Binary classes:** `["normal", "attack"]`.
- **Multiclass classes:** `["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Normal", "Reconnaissance", "Shellcode", "Worms"]`.

### `meta` keys

| Key | Meaning |
|---|---|
| `input_dim`, `num_classes`, `classes`, `task` | Model sizing and class names in index order |
| `num_clients`, `client_names`, `client_sizes` | `client_sizes[k] = {"train": n, "val": n}` |
| `client_class_counts` | `[client][class]` counts (train + val) for this task's classes |
| `client_attack_cat_counts` | The same for the 10 attack categories, whatever the task |
| `strategy`, `tag`, `params`, `seed`, `draws` | How the partition was made (`tag`, for example `dirichlet_a0.1`, is good for run names) |
| `skew` | `mean_tvd` (label skew, 0 = IID) and `size_cv` (size skew), per client and overall |
| `partition_file`, `partition_source`, `train_fingerprint` | Where the index plan is saved, and whether it was `created` or `loaded` |
| `class_weights` | **Global** weights from the pooled training data, capped and normalised. For the centralized baseline only, and only when weights are on for the task; clients should **not** use these (see Section 6) |
| `class_weights_raw`, `max_class_weight` | The same weights before the cap, and the cap that was applied (`None` = no cap). Pass `max_class_weight` to `local_class_weights` |
| `n_test`, `feature_names`, `dataset`, `dummy`, `warning` | `warning` is only present for dummy data |

### Things to handle on your side

- **Some clients are missing whole classes.** With `dirichlet` α=0.1 and binary labels, `client_3` has **0 normal rows** (3,489 attack rows). Its local false positive rate is undefined, and its local accuracy says little. Aggregate metrics with that in mind.
- **The domain split is a stand-in.** Each client is a service family (`no_service`, `web`, `dns_infra`, `mail`, `file_remote`), standing in for a network segment. `no_service` holds 60% of the rows. `service` is also a model input, so it's constant within each domain client.
- **Dummy data is synthetic and deliberately easy.** It's for wiring and tests only. Never report its numbers.

## 4. `build_model(cfg, seed=None)`

```python
from pq_fedids.models import build_model

model = build_model(cfg)      # nn.Module, sized from the data config and data.task
```

- **Sizing:** `input_dim` and `num_classes` come from the processed `metadata.json`, or from the dummy config, so the model always matches `load_partitions`. The model exposes `model.input_dim`, `model.num_classes`, `model.classes` and `model.task`.
- **Choosing the model:** `model=mlp` (default) or `model=cnn1d`. Both take the same `(batch, 65)` float32 input from `load_partitions`, so nothing else in your code changes.
- **MLP architecture:** 65 → 256 → 128 → 64 → `num_classes`, with ReLU and dropout 0.2.
- **1D-CNN architecture:** the 65 features are read as a 1-channel sequence of length 65 (the model adds the channel dimension itself). Three Conv1d blocks with 32, 64 and 96 channels (kernels 5, 5, 3, same padding), each with ReLU and dropout 0.2, and max pooling by 2 after the first two (65 → 32 → 16). Then global average and max pooling (192 values), and a head 192 → 144 → `num_classes`. The CNN is sized to stay close to the MLP, so update sizes and PQ overhead are comparable (Section 5).
- **No BatchNorm in either model,** so there are no running statistics (buffers) to average.
- **Output:** raw **logits** of shape `(batch, num_classes)`, even for binary. Get predictions with `logits.argmax(1)` and the attack probability with `logits.softmax(1)[:, 1]`.
- **Mode:** call `model.train()` for local training and `model.eval()` for evaluation, because of dropout.
- **Initial weights:** the same `cfg.seed` gives identical starting weights, and the caller's global random state isn't changed. Still, build the global model **once on the server** and send its weights. Clients should start from `set_weights`, not from their own initialisation.
- **Binary and multiclass models don't mix.** Their weights aren't interchangeable, and `set_weights` raises an error that names the head layer. The same goes for MLP and CNN weights: every client and the server must use the same `model=`.

### XGBoost is centralized only

XGBoost (Phase 7) is a centralized baseline, not a PyTorch model. Its trees can't be averaged with FedAvg, so it is **not** in `build_model`, and `pq_fedids.models` never imports it. `build_model` with `model=xgboost` raises:

```
ValueError: model=xgboost is a centralized baseline, not a PyTorch model, so build_model() does not build it (federated code needs nn.Module). Use pq_fedids.models.xgb_baseline (scripts/train_centralized.py model=xgboost).
```

Use it only as a reference point for what a strong centralized model reaches on the same data.

### Centralized reference numbers

These are the centralized baselines to compare federated runs against. They use the same processed UNSW-NB15 data and the same global test set as `load_partitions`. Each model uses its default loss. Values are the test mean ± std over seeds 42–46, and each default was chosen on validation data only.

| Model | Binary macro F1 | Binary FPR | Multiclass macro F1 | Multiclass FPR |
|---|---|---|---|---|
| MLP | 0.9045 ± 0.0027 | 0.0848 ± 0.0045 | 0.6123 ± 0.0116 | 0.0512 ± 0.0071 |
| 1D-CNN | 0.9007 ± 0.0026 | 0.0821 ± 0.0057 | 0.5823 ± 0.0156 | 0.0560 ± 0.0056 |
| XGBoost (centralized only) | 0.9188 ± 0.0003 | 0.0632 ± 0.0005 | 0.7046 ± 0.0045 | 0.0526 ± 0.0007 |

The CNN is close to the MLP on binary but clearly behind on multiclass. Its weakest classes are DoS (F1 0.28), Shellcode (0.54) and Worms (0.19). The feature columns have no natural order, so the convolution's "neighbouring features" carry no real meaning here, and the CNN's loss settings were copied from the MLP, not tuned for it.

## 5. `get_weights(model)` / `set_weights(model, weights)`

```python
from pq_fedids.models import get_weights, set_weights

weights = get_weights(model)        # list[np.ndarray] of float32, state_dict order (MLP 8 arrays, CNN 10)
set_weights(model, weights)         # checks the count and every shape before loading
```

- **MLP order** (8 arrays): `features.0.weight (256, 65)`, `features.0.bias`, `features.3.weight (128, 256)`, `features.3.bias`, `features.6.weight (64, 128)`, `features.6.bias`, `head.weight (C, 64)`, `head.bias (C,)`.
- **Copies:** `get_weights` returns **copies**, so training the model afterwards doesn't change arrays you've already sent.
- **Flower mapping:** `NumPyClient.get_parameters` returns `get_weights(model)`; `fit` and `evaluate` start with `set_weights(model, parameters)`.
- **1D-CNN order** (10 arrays): `features.0.weight (32, 1, 5)`, `features.0.bias`, `features.4.weight (64, 32, 5)`, `features.4.bias`, `features.8.weight (96, 64, 3)`, `features.8.bias`, `head.0.weight (144, 192)`, `head.0.bias`, `head.3.weight (C, 144)`, `head.3.bias (C,)`.
- **Update size** (measured and checked against `flwr.common.ndarrays_to_parameters`). This is the plaintext Person C encrypts and signs:

| Model | Task | Parameters | Bytes per update (as sent by Flower) |
|---|---|---|---|
| MLP | binary | 58,178 | **233,736 B** |
| MLP | multiclass | 58,698 | **235,816 B** |
| 1D-CNN | binary | 57,106 | **229,704 B** |
| 1D-CNN | multiclass | 58,266 | **234,344 B** |

The full reports come from `python scripts/model_summary.py data=unsw_nb15 model=mlp` (or `model=cnn1d`).

## 6. `build_loss(cfg, class_weights)` with local class weights

```python
from pq_fedids.models import build_loss, local_class_weights

# FL client: weights from its OWN training labels (ignored when weights are off for the task)
loss_fn = build_loss(cfg, local_class_weights(y_train, meta["num_classes"], meta["max_class_weight"]))
loss = loss_fn(model(X_batch), y_batch)     # logits + int64 targets
```

- **Same call for both tasks.** `build_loss` checks `model.loss.use_class_weights` for `cfg.data.task`. When weights are off (the multiclass default), it ignores what you pass and returns plain cross-entropy, so your client code doesn't change. To check: `from pq_fedids.models import class_weights_enabled; class_weights_enabled(cfg)`.
- **Loss options:** `model.loss.name=focal` switches to focal loss (`model.loss.focal_gamma`, default 2.0). `model.loss.use_class_weights=false` turns weighting off for both tasks.
- **Same loss defaults for the CNN.** `configs/model/cnn1d.yaml` has the same `loss` block as the MLP (binary weighted, multiclass unweighted). Everything in this section applies to both models.
- **Weights are used as given:** `build_loss` doesn't cap or rescale the weights you pass in. Make them with `local_class_weights` (FL) or take `meta["class_weights"]` (centralized).

### Multiclass: start with no class weights

**For multiclass, clients should start with no class weights** (the default). Local class weights caused high false alarms in the centralized baseline. In Phase 6, weighted cross-entropy flagged about **28% of normal flows as attacks**, mostly as Fuzzers. The reason is that balanced weights make Normal, by far the most common class, almost free to get wrong next to every attack class. Local weights in a client are made the same way, so the same effect is expected there, and it gets stronger on skewed clients.

The choice was made on **mean validation macro F1**, not on the test set. Setting: centralized MLP, UNSW-NB15 multiclass, seeds 42–46, mean ± std.

| Loss | Val macro F1 | Test macro F1 | Test FPR (normal flows flagged) |
|---|---|---|---|
| **CE, no class weights (default)** | **0.6273 ± 0.0082** | 0.6123 ± 0.0116 | **0.0512 ± 0.0071** |
| Focal (γ=2), no class weights | 0.6198 ± 0.0053 | 0.6005 ± 0.0061 | 0.0689 ± 0.0202 |
| Weighted CE, cap 10 | 0.5611 ± 0.0164 | 0.5702 ± 0.0174 | 0.2792 ± 0.0004 |
| Weighted CE, cap 50 | 0.5221 ± 0.0121 | 0.5263 ± 0.0083 | 0.2787 ± 0.0019 |

Unweighted isn't better everywhere. The detection rate drops from about 99.9% to 85.8%, and the rarest classes (Analysis, Worms) stay weak with every loss.

**Higher F1 is not better detection of the rarest attacks.** The unweighted model is usually right when it names Worms or Analysis (precision 0.58 and 0.93), but it **misses most of them**: test recall is only **0.135 ± 0.016 for Worms** (about 5 of 34 rows) and **0.114 ± 0.017 for Analysis** (about 10 of 91). Weighted CE catches most of them (recall 0.85 and 0.97) but is rarely right when it names them (precision 0.06 and 0.10). Neither loss solves these classes, so check per-class recall, not only macro F1, when you compare federated runs.

**Weighted stays available as an ablation.** It's one override, and the same call to `build_loss` then uses your local weights:

```bash
model.loss.use_class_weights.multiclass=true      # weighted multiclass (cap from model.loss.max_class_weight)
```

**Binary keeps class weights.** Its two weights are close (about 0.89 / 1.11) and gave FPR 0.085 ± 0.005 centrally.

### How the weights are made: balanced, capped at 50, normalised

This applies whenever weights are on: binary by default, multiclass only in the weighted ablation.


1. **Balanced:** w_c = n / (num_classes × count_c). A weight of 1 means the class has the average frequency; a class the client never sees gets 0.
2. **Capped:** each weight is clipped at `model.loss.max_class_weight` (default **50**). One very rare row can otherwise dominate a client's loss.
3. **Normalised:** all weights are rescaled so the mean over the classes that are present is 1.

With PyTorch's default `reduction="mean"`, weighted cross-entropy (and our focal loss) divides by the sum of the weights. Rescaling every weight by the same factor therefore **doesn't change the loss**; only the ratios matter. In other words, **the cap is what changes training**, and normalising just keeps the numbers readable and safe if `sum` reduction is ever used. A test checks this (`tests/test_class_weights.py`).

**Real example** (multiclass, `dirichlet` α=0.1, `client_4`: 51,327 training rows, of which **1 is Worms**):

| Class | Raw balanced weight | After cap 50 + normalise |
|---|---|---|
| Worms (1 row) | 5,132.7 | 1.962 |
| Analysis | 1,026.5 | 1.962 |
| Exploits | 513.3 | 1.962 |
| Backdoor | 190.1 | 1.962 |
| DoS | 45.8 (under the cap) | 1.798 |
| Normal | 0.156 | 0.006 |

The cap gives every class rarer than 1/50 of the average frequency the same weight. The four rarest classes here end up equal, which is the deliberate trade-off. If you want to compare, `model.loss.max_class_weight=null` turns the cap off, and `model.loss.name=focal` is the other option.

### Why not use `meta["class_weights"]` in clients

- **They use other clients' data.** They come from the pooled training data of *all* clients, so a real client could never know them; using them would quietly rely on everyone else's label counts.
- **They misweight skewed clients.** Under skew they don't match what the client actually holds.

`meta["class_weights"]` is for the **centralized** baseline (Phase 6). It goes through the same cap and normalisation: globally only Worms is above 50 (raw 89.7). The untouched values are in `meta["class_weights_raw"]`.

## 7. Runnable example (dummy data)

Save this as any `.py` file and run it with the venv active. It uses 5 Dirichlet clients and runs one local epoch each plus one FedAvg step, all without Flower. To try the CNN, add `"model=cnn1d"` to the overrides; nothing else changes.

```python
"""Person A interfaces on dummy data: 5 clients, one FedAvg round, no files needed."""
import torch
from hydra import compose, initialize_config_dir

from pq_fedids.data.loader import PROJECT_ROOT, load_partitions
from pq_fedids.models import build_loss, build_model, get_weights, local_class_weights, set_weights
from pq_fedids.utils.seed import set_seed

# 1. Config - the same as `data=dummy partition.strategy=dirichlet ...` on the command line
with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
    cfg = compose("default", overrides=["data=dummy", "data.task=binary",
                                        "partition.strategy=dirichlet", "partition.dirichlet_alpha=0.5"])
set_seed(cfg.seed)

# 2. Data - one ClientData per client; the global test set stays on the server
clients, (X_test, y_test), meta = load_partitions(cfg)
print(f"{meta['num_clients']} clients | input_dim={meta['input_dim']} | classes={meta['classes']}")


def train_one_epoch(model, X, y, loss_fn, lr=1e-3, batch_size=256):
    opt = torch.optim.Adam(model.parameters(), lr=lr)   # guide: Adam, lr 0.001, batch 128-256
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    model.train()
    for idx in torch.randperm(len(X)).split(batch_size):
        opt.zero_grad()
        loss_fn(model(X[idx]), y[idx]).backward()
        opt.step()


def accuracy(model, X, y) -> float:
    model.eval()                                        # dropout off
    with torch.no_grad():
        return float((model(torch.from_numpy(X)).argmax(dim=1).numpy() == y).mean())


# 3. Server - build the global model once
global_model = build_model(cfg)
global_weights = get_weights(global_model)
print(f"global model: {len(global_weights)} arrays | test accuracy before training: "
      f"{accuracy(global_model, X_test, y_test):.3f}")

# 4. One round - every client starts from the global weights and trains locally
updates = []
for k, (X_tr, y_tr, X_va, y_va) in enumerate(clients):
    model = build_model(cfg)
    set_weights(model, global_weights)
    # local weights: this client's labels only, capped at model.loss.max_class_weight, normalised
    loss_fn = build_loss(cfg, local_class_weights(y_tr, meta["num_classes"], meta["max_class_weight"]))
    train_one_epoch(model, X_tr, y_tr, loss_fn)
    updates.append((get_weights(model), len(y_tr)))
    print(f"client {k}: {len(y_tr):>5} train rows | local val accuracy {accuracy(model, X_va, y_va):.3f}")

# 5. FedAvg on the server - average weighted by each client's number of training rows
total = sum(n for _, n in updates)
global_weights = [sum(w[i] * n for w, n in updates) / total for i in range(len(global_weights))]
set_weights(global_model, global_weights)
print(f"test accuracy after 1 round: {accuracy(global_model, X_test, y_test):.3f}")
```

Output from running it on Person A's machine (Windows, CPU, seed 42). The data is **synthetic**, so treat these numbers only as a check that your setup runs. They are not results:

```
5 clients | input_dim=65 | classes=['normal', 'attack']
global model: 8 arrays | test accuracy before training: 0.431
client 0:   719 train rows | local val accuracy 1.000
client 1:   987 train rows | local val accuracy 0.982
client 2:   180 train rows | local val accuracy 0.810
client 3:  3185 train rows | local val accuracy 1.000
client 4:   328 train rows | local val accuracy 0.944
test accuracy after 1 round: 0.994
```

The row counts should match yours exactly. The accuracy values may differ slightly on other hardware or PyTorch versions.

## 8. Flower `NumPyClient` sketch

**Illustrative.** The `fit` and `evaluate` methods below were checked by calling them directly with flwr 1.46.0, *not* inside a running Flower simulation. It reuses the helpers from Section 7. The server side, strategy and simulation set-up are yours.

```python
import flwr as fl

class IDSClient(fl.client.NumPyClient):
    def __init__(self, cfg, data, meta):
        self.cfg, self.data = cfg, data
        self.model = build_model(cfg)
        self.loss_fn = build_loss(cfg, local_class_weights(data.y_train, meta["num_classes"],
                                                           meta["max_class_weight"]))

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        train_one_epoch(self.model, self.data.X_train, self.data.y_train, self.loss_fn)
        return get_weights(self.model), len(self.data.y_train), {}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(self.data.X_val))
            loss = self.loss_fn(logits, torch.from_numpy(self.data.y_val)).item()
        acc = float((logits.argmax(dim=1).numpy() == self.data.y_val).mean())
        return loss, len(self.data.y_val), {"accuracy": acc}
```

`evaluate` here uses the client's **local** validation split. Global evaluation on `X_test, y_test` belongs on the server. For that, use `from pq_fedids.evaluation.metrics import evaluate` (completed in Phase 6). `evaluate(model, X, y)` returns accuracy, precision, recall, macro F1, per-class F1, FPR, ROC-AUC, PR-AUC and the confusion matrix, for either model.
