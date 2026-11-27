
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

FILES = [
    "item_common_master.csv",
    "item_crosswalk.csv",
    "item_relationship.csv",
    "item_mapping_audit.csv",
    "item_review_queue.csv",
]

for filename in FILES:
    path = DATA_DIR / filename

    print("\n" + "=" * 80)
    print(filename)
    print("=" * 80)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nNumber of columns:", len(df.columns))
    print("Number of records:", len(df))

    print("\nFirst two records as dictionaries:")
    for record in df.head(2).to_dict(orient="records"):
        for key, value in record.items():
            print(f"{key}: {value}")
        print("-" * 50)

    print("\nNull counts:")
    print(df.isna().sum().to_dict())

    if "is_current" in df.columns:
        print("\nCurrent mapping value distribution:")
        print(df["is_current"].value_counts(dropna=False).to_dict())

    if "master_status" in df.columns:
        print("\nMaster status distribution:")
        print(df["master_status"].value_counts(dropna=False).to_dict())
