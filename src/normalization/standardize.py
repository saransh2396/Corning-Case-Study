
import pandas as pd
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "bronze_item_source.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "silver_item_standardized.csv"
)


def normalize_text(text):
    """Standardize text without removing technical information."""

    if pd.isna(text):
        return None

    text = str(text).upper()

    # Standardize common punctuation and separators
    text = text.replace(";", " ")
    text = text.replace(",", " ")
    text = text.replace("-", " ")
    text = text.replace("_", " ")

    # Standardize spacing around selected technical units
    text = re.sub(r"(\d)(PSI)\b", r"\1 PSI", text)
    text = re.sub(r"(\d)(W)\b", r"\1 W", text)
    text = re.sub(r"(\d)(IN)\b", r"\1 IN", text)

    # Replace common abbreviations
    replacements = {
        r"\bBRG\b": "BEARING",
        r"\bHYD\b": "HYDRAULIC",
        r"\bL/MIN\b": "LPM",
        r"\bMTR\b": "M",
    }

    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)

    # Remove repeated whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_manufacturer(value):
    if pd.isna(value):
        return None

    return str(value).strip().upper()


def normalize_mpn(value):
    if pd.isna(value):
        return None

    # Preserve meaningful separators and technical characters
    return re.sub(r"\s+", "", str(value).upper()).strip()


def normalize_category(value):
    if pd.isna(value):
        return None

    return str(value).strip().upper()


def normalize_uom(value):
    if pd.isna(value):
        return None

    uom_mapping = {
        "PCS": "EA",
        "PC": "EA",
        "ST": "EA",
        "NOS": "EA",
    }

    value = str(value).strip().upper()

    return uom_mapping.get(value, value)


def create_silver_records(bronze_df):

    silver_df = pd.DataFrame()

    silver_df["standardized_item_id"] = (
        bronze_df["source_record_id"].apply(
            lambda x: f"STD-{x.split('-')[-1]}"
        )
    )

    silver_df["source_record_id"] = bronze_df["source_record_id"]

    silver_df["normalized_description"] = (
        bronze_df["raw_description"].apply(normalize_text)
    )

    silver_df["normalized_manufacturer"] = (
        bronze_df["source_manufacturer"].apply(normalize_manufacturer)
    )

    silver_df["normalized_mpn"] = (
        bronze_df["source_mpn"].apply(normalize_mpn)
    )

    silver_df["normalized_category"] = (
        bronze_df["source_category"].apply(normalize_category)
    )

    silver_df["detected_language"] = "UNKNOWN"

    silver_df["normalized_uom"] = (
        bronze_df["source_uom"].apply(normalize_uom)
    )

    silver_df["normalization_status"] = "COMPLETED"
    silver_df["normalization_version"] = "1.0"

    silver_df["processed_at"] = pd.Timestamp.now(tz="UTC").isoformat()

    return silver_df


def main():

    bronze_df = pd.read_csv(INPUT_FILE)

    silver_df = create_silver_records(bronze_df)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    silver_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("Silver standardization completed")
    print("Records:", len(silver_df))
    print("Columns:", len(silver_df.columns))
    print("Output:", OUTPUT_FILE)

    print("\nSample standardized records:")
    print(silver_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
