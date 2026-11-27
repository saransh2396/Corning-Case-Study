
from pathlib import Path

# Project root directory
project_root = Path("common_item_master")

# Folder structure
folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src/normalization",
    "src/extraction",
    "src/matching",
    "src/validation",
    "src/common_master",
    "config",
    "tests",
    "outputs",
    "docs",
]

# Create folders
for folder in folders:
    (project_root / folder).mkdir(parents=True, exist_ok=True)

# Files to create
files = [
    "data/raw/sample_items.xlsx",
    "config/taxonomy.yaml",
    "config/matching_rules.yaml",
    "notebooks/exploratory_analysis.ipynb",
    "src/__init__.py",
    "src/normalization/__init__.py",
    "src/extraction/__init__.py",
    "src/matching/__init__.py",
    "src/validation/__init__.py",
    "src/common_master/__init__.py",
    "tests/__init__.py",
    "requirements.txt",
    "README.md",
]

for file in files:
    path = project_root / file

    if not path.exists():
        path.touch()

print("Project structure created successfully!")
print(f"Location: {project_root.resolve()}")
