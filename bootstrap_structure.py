"""
bootstrap_structure.py
----------------------
Run ONCE from the project root to create the official PQ-FedIDS folder layout
(Project Guide, Section 7). It never overwrites a file that already exists,
so it is safe to run again.

    python bootstrap_structure.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Folders from the guide. Person A owns data/, models/, evaluation/metrics.py,
# scripts/preprocess.py and scripts/train_centralized.py. The others are
# created too, so Person B and C find the layout they expect.
FOLDERS = [
    "configs/data", "configs/model", "configs/fl", "configs/pq",
    "data/raw", "data/interim", "data/processed",
    "src/pq_fedids/data", "src/pq_fedids/models", "src/pq_fedids/evaluation",
    "src/pq_fedids/utils", "src/pq_fedids/fl", "src/pq_fedids/pq",
    "src/pq_fedids/attacks",
    "scripts", "notebooks", "tests", "docs", "keys",
    "results/metrics", "results/figures", "results/models", "results/logs",
    "results/reports",
]

# Python packages need an __init__.py so they can be imported.
PACKAGES = [
    "src/pq_fedids", "src/pq_fedids/data", "src/pq_fedids/models",
    "src/pq_fedids/evaluation", "src/pq_fedids/utils", "src/pq_fedids/fl",
    "src/pq_fedids/pq", "src/pq_fedids/attacks",
]

# Empty Person A files we will fill in during later phases.
PERSON_A_FILES = [
    "src/pq_fedids/data/loader.py", "src/pq_fedids/data/preprocess.py",
    "src/pq_fedids/data/partition.py", "src/pq_fedids/models/mlp.py",
    "src/pq_fedids/models/cnn1d.py", "src/pq_fedids/models/autoencoder.py",
    "src/pq_fedids/evaluation/metrics.py",
    "scripts/preprocess.py", "scripts/train_centralized.py",
]

# Git does not track empty folders; a .gitkeep keeps them in the repo.
GITKEEP_DIRS = ["data/raw", "data/interim", "data/processed", "results", "keys",
                "notebooks", "docs", "tests"]


def touch(path: Path, content: str = "") -> bool:
    """Create a file only if it does not exist. Returns True if created."""
    if path.exists():
        return False
    path.write_text(content, encoding="utf-8")
    return True


def main() -> None:
    created = 0
    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    for pkg in PACKAGES:
        created += touch(ROOT / pkg / "__init__.py", '"""PQ-FedIDS package."""\n')

    for f in PERSON_A_FILES:
        created += touch(ROOT / f, f'"""{Path(f).name}: implemented in a later phase."""\n')

    for d in GITKEEP_DIRS:
        created += touch(ROOT / d / ".gitkeep")

    print(f"Folder structure ready at: {ROOT}")
    print(f"New files created: {created} (existing files were left untouched)")


if __name__ == "__main__":
    main()
