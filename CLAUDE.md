# PQ-FedIDS — Person A (Data and Models)

Claude Code reads this file at the start of every session. Keep it short and current.

## Project
PQ-FedIDS: Post-Quantum Federated Intrusion Detection System. Final-year major project.
The full spec is `docs/PQ-FedIDS_Project_Guide.docx`. My working brief is `docs/person_a_master_prompt.md`.
Read both before any non-trivial task. Sections 5, 6, 7, 9 and 13 of the guide matter most.

I am **Person A**. I own only:
- `src/pq_fedids/data/` (loader.py, preprocess.py, partition.py)
- `src/pq_fedids/models/` (mlp.py, cnn1d.py, autoencoder.py)
- `src/pq_fedids/evaluation/metrics.py`
- `scripts/preprocess.py`, `scripts/train_centralized.py`
- my configs: `configs/data/*`, `configs/model/*`
- tests for the above in `tests/`

Do NOT edit `fl/`, `attacks/`, `pq/`, `evaluation/overhead.py`, Docker files or other people's scripts.
Shared files (`configs/default.yaml`, `README.md`) change only after asking me.

## Interfaces I must deliver (contract with Person B and C — do not change signatures)
- `load_partitions(cfg)` -> one train set per client + one global test set (no client ever trains on it)
- `build_model(cfg)` -> PyTorch `nn.Module`; weights move as a list of NumPy arrays (Flower format)
- `evaluate(model, X, y)` -> dict of metrics (accuracy, precision, recall, macro F1, per-class F1, FPR, ROC-AUC, PR-AUC, confusion matrix)

## How to work with me
- I am learning. Work **one phase at a time** from the master prompt (Phases 1–12) and **stop for my confirmation** before the next phase.
- Before writing a file, explain what it does and why. Explain important functions.
- Write complete, runnable code with imports, error handling and comments. No pseudocode.
- After writing code, **run it** and show me the real output. Never invent accuracy, F1 or any result.
- If a download or install fails, tell me plainly and suggest a legitimate alternative.
- Label things clearly as: completed, pending, or illustrative example.

## Rules (from the guide)
- Python 3.11, PyTorch, pandas, NumPy, scikit-learn, XGBoost, PyArrow, Hydra configs, pytest.
- Every run: one config + one fixed seed (`pq_fedids.utils.seed.set_seed`), saved with results.
- Preprocessing: drop duplicates, NaN, inf; drop IPs, ports-as-IDs, flow IDs, timestamps.
- **No leakage:** split first, then fit encoders/scalers on training data only; reuse for val/test.
- Class imbalance: class weights or focal loss — never oversample before the split.
- Partitions: IID, Dirichlet (alpha 0.1 / 0.5 / 10), domain, quantity skew.
- CIC-IDS2017: use a corrected version (Engelen et al. 2021) and record which.
- Starting hyperparameters: Adam, lr 0.001, batch 128–256.
- Never commit `data/`, `results/`, `keys/`.

## Commands
- Activate env (Windows): `.venv\Scripts\Activate.ps1`  (Linux/macOS: `source .venv/bin/activate`)
- Check environment: `python scripts/check_env.py`
- Tests: `pytest -q`
- Explore raw data (read-only): `python scripts/explore_data.py data=unsw_nb15`
- Preprocess: `python scripts/preprocess.py data=unsw_nb15`
- Build all client partitions + reports: `python scripts/make_partitions.py data=unsw_nb15`
- Person B entry point: `clients, (X_test, y_test), meta = load_partitions(cfg)` (`data=dummy` needs no files)
- Model + update size report: `python scripts/model_summary.py data=unsw_nb15 model=mlp`
- Person B model API: `from pq_fedids.models import build_model, get_weights, set_weights, build_loss`
- Centralized training: `python scripts/train_centralized.py data=unsw_nb15 model=mlp data.task=binary` (5 seeds: add `-m ... seed=42,43,44,45,46`)
- Metrics API: `from pq_fedids.evaluation.metrics import evaluate, compute_metrics` (`evaluate(model, X, y)`)
- 1D-CNN (same API as the MLP, `model=cnn1d`): `python scripts/train_centralized.py -m data=unsw_nb15 model=cnn1d data.task=binary,multiclass seed=42,43,44,45,46`
- XGBoost baseline (centralized only, not in `build_model`): `python scripts/train_centralized.py model=xgboost data.task=multiclass`
- Compare settings / models: `python scripts/compare_centralized.py --model xgboost --task binary --min-runs 5`, `... --across-models mlp xgboost --task multiclass`

## Outputs go to
`data/processed/` (Parquet), `results/metrics/`, `results/figures/`, `results/models/`, `results/logs/`, `results/reports/`, `results/runs/centralized/<model>_<data>_<task>_<config id>/seed<N>/` (one folder per run + `summary.md` over seeds).

## Progress log (update at the end of each phase)
- Phase 1: COMPLETED 2026-12-15 — Python 3.11.9 (installed via winget, user scope), `.venv` created, torch 2.15.0+cpu, all requirements + `pip install -e .` installed, `check_env.py` passes all checks.
- Phase 2: COMPLETED 2026-12-15 — official UNSW-NB15 partitioned CSVs (train 175,341 / test 82,332 rows, 45 cols). `loader.py` (raw loading), `scripts/explore_data.py`, `tests/test_loader.py` (8 pass). Report: `results/reports/unsw_nb15_exploration.md`. Key facts for Phase 3: 0 missing/inf; train has 67,601 duplicate rows ignoring `id`; 4,247 test rows identical to train rows; Worms only 174 rows.
- Phase 3: COMPLETED 2026-12-15 — `preprocess.py` (clean → rules A/B/C → stratified 72/8/20 split, seed 42 → `TabularPreprocessor` fitted on train only → class weights). 257,673 raw → 153,269 cleaned → train 110,353 / val 12,190 / test 30,513, 65 float32 features. Outputs in `data/processed/unsw_nb15/` (+ `metadata.json` with class weights), report `results/reports/unsw_nb15_preprocessing.json`. 23 tests pass. Choices kept after review: drop/clip columns before dedup; proto threshold 0.1% of cleaned train; val/test rows whose model input equals a train row are dropped (72 val, 141 test); rule C tie-break = rarer class wins (Worms 171 rows kept).
- Phase 4: COMPLETED 2026-12-17 — `partition.py` (IID, Dirichlet on attack_cat with min client size 1,000 + seeded redraws, domain = service families as a network-segment proxy, quantity skew Dir(0.5)) and `load_partitions(cfg)` in `loader.py` (splits train.parquet only; 10% local val per client; task from `data.task`; `data=dummy` option). Index plans in `data/processed/unsw_nb15/partitions/*.npz`, reused while the train fingerprint and settings match. Mean TVD: IID 0.006, α10 0.063, α0.5 0.266, α0.1 0.469, domain 0.309, quantity 0.007 (size CV 1.157). Reports `results/reports/unsw_nb15_partitions*`, heatmaps `results/figures/unsw_nb15_partition_*.png`. 61 tests pass. New partition settings live in `configs/data/*.yaml` (`data.partition`); shared `default.yaml` untouched.
- Phase 5: COMPLETED 2026-12-17 — `models/mlp.py` (65→256→128→64→C, ReLU, dropout 0.2, norm none|layernorm, no BatchNorm), `build_model(cfg)` in `models/__init__.py` (dims from metadata/dummy via `loader.dataset_dims`, init from cfg.seed inside `fork_rng`), `models/weights.py` (get/set_weights in state_dict order, copies; size report), `models/losses.py` (weighted CE, focal). Size: binary 58,178 params = 232,712 B raw / 233,736 B as sent by Flower; multiclass 58,698 = 234,792 / 235,816 B (checked against flwr). 87 tests pass.
- Phase 5 addendum (2026-12-17, committed `8058ad3`): `model.loss.max_class_weight` (default 50, null = no cap) in `data/class_weights.py` — balanced weights clipped at the cap, then normalised to mean 1 over present classes. Applied in `local_class_weights(y, C, max_weight)` (FL clients; exported from `pq_fedids.models`) and to the global `meta["class_weights"]` in `load_partitions` (raw kept in `class_weights_raw`). Interface doc for Person B: `docs/person_a_interfaces.md` (uncommitted; docs/ is Person C's per guide §13). 104 tests pass.
- Phase 6: COMPLETED 2026-12-17 — `evaluation/metrics.py` (`evaluate`/`compute_metrics`: accuracy, macro P/R/F1, per-class P/R/F1/FPR/AUCs, attack-vs-normal FPR/detection rate/ROC/PR-AUC, confusion matrix; missing class -> NaN + MissingClassWarning), `models/training.py` (train_one_epoch, predict_logits/proba, build_optimizer, EarlyStopping), `load_centralized(cfg)` in loader.py, `scripts/train_centralized.py` (Adam 0.001, batch 256, ≤50 epochs, early stop on val macro F1 patience 5 — settings in `model.centralized`; test scored once). Weighted CE (cap 50), 5 seeds (42–46), test mean ± std: binary macro F1 0.9045 ± 0.0027, FPR 0.0848 ± 0.0045; multiclass macro F1 0.5263 ± 0.0083, FPR 0.2787 ± 0.0019 (Normal→Fuzzers confusion; rare classes high recall, low precision). Seed reruns reproduce exactly. 132 tests pass.
- Phase 6 addendum (2026-12-24): multiclass loss ablation, 5 seeds each, chosen on MEAN VAL macro F1 — CE no weights 0.6273 (test F1 0.6123 ± 0.0116, FPR 0.0512 ± 0.0071) > focal γ2 no weights 0.6198 > weighted cap 10 0.5611 > weighted cap 50 0.5221. Default is now `model.loss.use_class_weights: {binary: true, multiclass: false}` (`class_weights_enabled(cfg)` in losses.py; ablation: `model.loss.use_class_weights.multiclass=true`). Binary unchanged. `scripts/compare_centralized.py` builds the table (`results/reports/centralized_mlp_unsw_nb15_multiclass_comparison.md`). New defaults reproduce the earlier seed-42 runs exactly. 134 tests pass. Interface doc updated (still uncommitted).
- Phase 7: COMPLETED 2026-12-24 — `models/xgb_baseline.py` (XGBClassifier hist, ≤1000 rounds, early stop 50 on val macro F1 via custom metric, lr 0.1, depth 6, subsample/colsample 0.8, sample weights = capped class weights rescaled to mean 1; importance = total-gain share from used trees), `configs/model/xgboost.yaml`, `model=xgboost` branch in train_centralized.py (model.json, feature_importance.csv, plots `results/figures/xgboost_*_feature_importance.png`); `build_model` refuses xgboost and `pq_fedids.models` never imports it. config_id hashes the EFFECTIVE use_class_weights. SELECTION RULE (all models, `compare_centralized.select_setting`): highest mean val macro F1; within one std of it = tie; among ties lowest mean val FPR — tie rule ADDED AFTER seeing the XGBoost multiclass near-tie (weighted 0.7072 ± 0.0136 vs unweighted 0.7056 ± 0.0079, val FPR 0.186 vs 0.051), so it is not pre-registered. XGBoost defaults: no sample weights for both tasks (MLP defaults unchanged under the rule). Test mean ± std, XGBoost vs MLP: binary macro F1 0.9188 ± 0.0003 vs 0.9045 ± 0.0027, FPR 0.0632 vs 0.0848; multiclass 0.7046 ± 0.0045 vs 0.6123 ± 0.0116, FPR 0.0526 vs 0.0512 (weighted XGBoost alternative: 0.7172 ± 0.0115, FPR 0.1853). Reports `results/reports/centralized_unsw_nb15_<task>_mlp_vs_xgboost.md`. 147 tests pass.
- Phase 8: COMPLETED 2026-12-24 (commit `90be02c`) — `models/cnn1d.py` (65 features as a 1-channel sequence; 3 Conv1d blocks 32/64/96 ch, kernels 5/5/3, same padding, ReLU + dropout 0.2, MaxPool 2 after blocks 1–2; global avg+max pool; head 192→144→C; no BatchNorm), registered in `build_model` (`model=cnn1d`), `configs/model/cnn1d.yaml` (loss defaults inherited from the MLP, not re-tuned). Size: binary 57,106 params / 229,704 B as sent by Flower; multiclass 58,266 / 234,344 B (MLP 233,736 / 235,816 B). Test mean ± std over seeds 42–46, CNN vs MLP vs XGBoost: binary macro F1 0.9007 ± 0.0026 vs 0.9045 vs 0.9188, FPR 0.0821 vs 0.0848 vs 0.0632; multiclass 0.5823 ± 0.0156 vs 0.6123 vs 0.7046, FPR 0.0560 vs 0.0512 vs 0.0526 (CNN weakest on DoS 0.282, Shellcode 0.535, Worms 0.185). Reports `results/reports/centralized_unsw_nb15_<task>_mlp_vs_xgboost_vs_cnn1d.md`. Caveat: column order is arbitrary, so convolution locality has no physical meaning. 160 tests pass. All 10 CNN runs early-stopped (longest: multiclass seed 44, 45 epochs, best at 40).
