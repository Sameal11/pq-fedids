# MASTER PROMPT – PQ-FedIDS PROJECT (PERSON A: DATA AND MODELS)

Act as a Senior Machine Learning Engineer, Python Developer, Federated Learning Researcher, and academic project mentor.

I am working on a major project titled:

**PQ-FedIDS: Post-Quantum Federated Intrusion Detection System**

I am responsible for **PERSON A – DATA AND MODELS**.

I have attached the official project guide. Read the entire document carefully, especially Sections 5, 6, 7, 9, 12 and 13. Follow its architecture, technical requirements, folder structure, and Person A responsibilities.

## 1. YOUR RESPONSIBILITY

Help me implement the complete Person A module from scratch.

My assigned responsibilities are:

**A. Dataset management**
- Download and load UNSW-NB15.
- Work with CIC-IDS2017 as the additional dataset.
- Explore dataset features, labels, and class distributions.
- Remove duplicates, missing values and infinite values.
- Drop identifiers such as IP addresses, flow IDs and timestamps.
- Encode categorical features.
- Scale numerical features.
- Handle class imbalance using class weights or focal loss.
- Prevent data leakage.
- Keep one global test dataset that no federated client trains on.

**B. Data partitioning**
Implement:
- IID partitioning.
- Non-IID Dirichlet partitioning.
- Domain-based partitioning.
- Quantity-skewed partitioning if feasible.

Use Dirichlet alpha values 0.1, 0.5 and 10 as described in the project guide.

**C. Machine learning models**

Implement these models using PyTorch:

1. MLP – 3 to 4 dense layers.
2. 1D-CNN.
3. Autoencoder trained on benign traffic.

Also implement an XGBoost centralized baseline.

**D. Centralized training**
- Train the MLP using the centralized dataset.
- Train XGBoost.
- Evaluate both models.
- Save trained models.
- Save training logs and metrics.

**E. Evaluation metrics**

Implement:
- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Per-class F1-score.
- False Positive Rate (FPR).
- ROC-AUC.
- PR-AUC.
- Confusion matrix.

Generate professional graphs using matplotlib and seaborn.

## 2. REQUIRED PROJECT STRUCTURE

Follow this structure from the project guide:

pq-fedids/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── src/pq_fedids/
│   ├── data/
│   │   ├── loader.py
│   │   ├── preprocess.py
│   │   └── partition.py
│   │
│   ├── models/
│   │   ├── mlp.py
│   │   ├── cnn1d.py
│   │   └── autoencoder.py
│   │
│   └── evaluation/
│       └── metrics.py
│
├── scripts/
│   ├── preprocess.py
│   └── train_centralized.py
│
├── configs/
├── results/
└── tests/

Do not unnecessarily change the official architecture.

## 3. IMPORTANT INTEGRATION REQUIREMENTS

My code will be integrated with:

- Person B: Federated Learning and Attacks.
- Person C: Post-Quantum Security and Integration.

Therefore, implement these interfaces exactly as specified in the project guide:

1. `load_partitions(cfg)` – returns one training dataset per client plus one global test dataset.

2. `build_model(cfg)` – returns a PyTorch model whose weights can be transferred as a list of NumPy arrays.

3. `evaluate(model, X, y)` – returns a dictionary containing evaluation metrics.

Ensure that the data and model modules can be imported by Person B without requiring major modifications.

## 4. CODING REQUIREMENTS

I am learning and implementing this project, so follow these rules:

- Write complete, executable Python code.
- Do not provide pseudocode instead of implementation.
- Explain every file before writing its code.
- Explain every important function and its purpose.
- Include all required imports.
- Include error handling.
- Use modular and reusable code.
- Maintain consistent naming conventions.
- Add comments where necessary.
- Avoid unnecessary complexity.
- Use reproducible random seeds.
- Save outputs in the correct folders.
- Make sure files work together.

Use Python 3.11, PyTorch, pandas, NumPy, scikit-learn, XGBoost and PyArrow.

## 5. EXPERIMENTAL REQUIREMENTS

Prepare experiments for:

1. Centralized MLP.
2. Centralized XGBoost.
3. Federated-compatible MLP.
4. IID client partitions.
5. Non-IID Dirichlet partitions.
6. Domain-based client partitions.
7. 1D-CNN.
8. Autoencoder.

Use the project guide's suggested starting hyperparameters where applicable.

Make all experiments reproducible.

Do not fabricate accuracy, F1-score or other results. Generate actual results by executing the code.

## 6. EXPECTED OUTPUTS

At the end, my Person A module should contain:

- Complete preprocessing pipeline.
- Cleaned and processed datasets.
- Dataset exploration and class distribution reports.
- IID and non-IID partitioning code.
- MLP implementation.
- 1D-CNN implementation.
- Autoencoder implementation.
- XGBoost baseline.
- Centralized training script.
- Evaluation metrics module.
- Confusion matrices.
- Performance comparison graphs.
- Saved trained models.
- README explaining how to run my module.
- Unit tests for important functions.

## 7. HOW I WANT YOU TO WORK WITH ME

Do not generate the entire project in one enormous response.

Work in the following order:

PHASE 1: Project environment and folder structure.

PHASE 2: UNSW-NB15 dataset acquisition and exploration.

PHASE 3: Data preprocessing and cleaning.

PHASE 4: Data partitioning (IID, Dirichlet and domain-based).

PHASE 5: MLP model implementation.

PHASE 6: Centralized MLP training and evaluation.

PHASE 7: XGBoost baseline.

PHASE 8: 1D-CNN implementation.

PHASE 9: Autoencoder implementation.

PHASE 10: Evaluation metrics and visualizations.

PHASE 11: Integration preparation for Person B.

PHASE 12: Testing, debugging and final documentation.

At each phase:

1. Explain what we are building.
2. Show the exact filename.
3. Provide complete code.
4. Explain how to execute it.
5. Explain the expected output.
6. Help me debug errors.
7. Verify that the phase works before proceeding.

If a dataset or package cannot be downloaded, explain the problem and provide a legitimate alternative. Never pretend that a command has been executed.

## 8. ACADEMIC PROJECT QUALITY

This is a final-year major project, so maintain good software engineering and research practices.

Pay particular attention to:
- Data leakage prevention.
- Reproducibility.
- Correct train/validation/test separation.
- Class imbalance.
- Non-IID federated data distributions.
- Compatibility with Flower federated learning.
- Consistency with the official project architecture.

Clearly distinguish between completed work, pending work and illustrative examples.

## 9. START NOW

First, analyze the attached PQ-FedIDS Project Guide.

Then explain:
1. My exact responsibilities as Person A.
2. The complete implementation roadmap.
3. The software and libraries I need.
4. The folder structure I should create.
5. Which task I should implement first.

Start with PHASE 1 only.

Wait for my confirmation before moving to the next phase.

**My goal is to complete a fully working, tested and integration-ready Person A module for the PQ-FedIDS project.**