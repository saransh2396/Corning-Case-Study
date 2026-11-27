
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "synthetic_data.xlsx"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "bronze_item_source.csv"


# --------------------------------------------------
# 2. Load raw source data
# --------------------------------------------------

def load_source_data(file_path):

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_excel(file_path)

    print("Raw data loaded successfully")
    print("Shape:", df.shape)

    return df


# --------------------------------------------------
# 3. Validate source columns
# --------------------------------------------------

def validate_source_data(df):

    required_columns = [
        "S. No.",
        "ERP",
        "Item ID",
        "Raw Description",
        "UOM",
        "Pack",
        "Mfr",
        "MPN",
        "Category",
        "Qty",
        "Unit Price"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["S. No."].isnull().any():
        raise ValueError("Source row numbers cannot be missing.")

    if df["S. No."].duplicated().any():
        raise ValueError("Duplicate source row numbers found.")

    if df["ERP"].isnull().any():
        raise ValueError("ERP identifier cannot be missing.")

    if df["Raw Description"].isnull().any():
        raise ValueError("Raw descriptions cannot be missing.")

    print("Source data validation successful")


# --------------------------------------------------
# 4. Transform raw records into Bronze schema
# --------------------------------------------------

def create_bronze_records(df):

    bronze_df = pd.DataFrame()

    # Internal source identifier
    bronze_df["source_record_id"] = (
        df["S. No."].apply(
            lambda x: f"SRC-{int(x):06d}"
        )
    )

    # Preserve source information
    bronze_df["source_system"] = df["ERP"]
    bronze_df["source_item_id"] = df["Item ID"]
    bronze_df["source_row_number"] = df["S. No."]
    bronze_df["raw_description"] = df["Raw Description"]

    bronze_df["source_uom"] = df["UOM"]
    bronze_df["source_pack"] = df["Pack"]

    bronze_df["source_manufacturer"] = df["Mfr"]
    bronze_df["source_mpn"] = df["MPN"]
    bronze_df["source_category"] = df["Category"]

    bronze_df["purchase_quantity"] = df["Qty"]
    bronze_df["source_unit_price"] = df["Unit Price"]

    # Currency is not supplied in the dataset
    bronze_df["currency_code"] = pd.NA

    # Ingestion metadata
    bronze_df["source_extract_id"] = "SYNTHETIC-EXTRACT-001"

    bronze_df["ingested_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    return bronze_df


# --------------------------------------------------
# 5. Save Bronze records
# --------------------------------------------------

def save_bronze_data(bronze_df, output_file):

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bronze_df.to_csv(
        output_file,
        index=False
    )

    print("Bronze data saved successfully")
    print("Output:", output_file)


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

def main():

    raw_df = load_source_data(INPUT_FILE)

    validate_source_data(raw_df)

    bronze_df = create_bronze_records(raw_df)

    save_bronze_data(bronze_df, OUTPUT_FILE)

    print("\nBronze Data Summary")
    print("-------------------")
    print("Records:", len(bronze_df))
    print("Columns:", len(bronze_df.columns))
    print("Unique source IDs:",
          bronze_df["source_record_id"].nunique())

    # print("\nSample Bronze Records:")
    # print(bronze_df.head())


if __name__ == "__main__":
    main()
