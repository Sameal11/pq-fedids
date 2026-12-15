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
- Centralized training: `python scripts/train_centralized.py data=unsw_nb15 model=mlp`

## Outputs go to
`data/processed/` (Parquet), `results/metrics/`, `results/figures/`, `results/models/`, `results/logs/`, `results/reports/`.

## Progress log (update at the end of each phase)
- Phase 1: COMPLETED 2026-12-15 — Python 3.11.9 (installed via winget, user scope), `.venv` created, torch 2.15.0+cpu, all requirements + `pip install -e .` installed, `check_env.py` passes all checks.
- Phase 2: COMPLETED 2026-12-15 — official UNSW-NB15 partitioned CSVs (train 175,341 / test 82,332 rows, 45 cols). `loader.py` (raw loading), `scripts/explore_data.py`, `tests/test_loader.py` (8 pass). Report: `results/reports/unsw_nb15_exploration.md`. Key facts for Phase 3: 0 missing/inf; train has 67,601 duplicate rows ignoring `id`; 4,247 test rows identical to train rows; Worms only 174 rows.
- Phase 3: COMPLETED 2026-12-15 — `preprocess.py` (clean → rules A/B/C → stratified 72/8/20 split, seed 42 → `TabularPreprocessor` fitted on train only → class weights). 257,673 raw → 153,269 cleaned → train 110,353 / val 12,190 / test 30,513, 65 float32 features. Outputs in `data/processed/unsw_nb15/` (+ `metadata.json` with class weights), report `results/reports/unsw_nb15_preprocessing.json`. 23 tests pass. Choices kept after review: drop/clip columns before dedup; proto threshold 0.1% of cleaned train; val/test rows whose model input equals a train row are dropped (72 val, 141 test); rule C tie-break = rarer class wins (Worms 171 rows kept).
