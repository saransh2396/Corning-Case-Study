
import re
import uuid
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from fractions import Fraction


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BRONZE_FILE = PROJECT_ROOT / "data" / "processed" / "bronze_item_source.csv"
SILVER_FILE = PROJECT_ROOT / "data" / "processed" / "silver_item_standardized.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "item_attribute_value.csv"


# ============================================================
# 2. CONFIGURATION
# ============================================================

CONFIDENCE_SCORE = 0.95

# Expected attributes for each category.
# Every item receives a row for each expected attribute,
# even when the attribute cannot be extracted.

CATEGORY_ATTRIBUTES = {
    "BEARINGS": [
        "bearing_designation",
        "seal_type",
    ],

    "VALVES": [
        "valve_type",
        "material",
        "nominal_size",
        "pressure_rating",
    ],

    "TRANSFORMER": [
        "input_voltage",
        "output_voltage",
        "power_rating",
    ],

    "PNEUMATICS": [
        "equipment_type",
        "connection_size",
        "connection_standard",
        "pressure_rating",
    ],

    "FASTENERS": [
        "fastener_type",
        "thread_size",
        "length",
        "material",
        "coating",
        "strength_grade",
    ],

    "PUMPS": [
        "pump_type",
        "flow_rate",
        "pressure_rating",
    ],

    "PPE": [
        "product_type",
        "material",
        "color",
        "size",
    ],

    "CABLE": [
        "cable_type",
        "core_count",
        "cross_section",
        "length",
    ],
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def clean_text(value):
    """Convert a value into uppercase searchable text."""

    if pd.isna(value):
        return ""

    return str(value).upper().strip()


def extract_first(pattern, text, group=1):
    """Extract the first regex match."""

    match = re.search(pattern, text, flags=re.IGNORECASE)

    if match:
        return match.group(group)

    return None


def make_attribute(
    standardized_item_id,
    attribute_name,
    value=None,
    normalized_value=None,
    data_type="STRING",
    unit=None,
    extraction_source=None,
    extraction_method="REGEX",
):
    """Create one standardized attribute record."""

    if value is not None:
        status = "EXTRACTED"
        confidence = CONFIDENCE_SCORE
    else:
        status = "NOT_STATED"
        confidence = 0.0

    return {
        "attribute_value_id": str(uuid.uuid4()),
        "standardized_item_id": standardized_item_id,
        "attribute_name": attribute_name,
        "attribute_value": value,
        "normalized_value": normalized_value,
        "data_type": data_type,
        "unit": unit,
        "extraction_source": extraction_source if value is not None else None,
        "extraction_method": extraction_method if value is not None else None,
        "confidence_score": confidence,
        "attribute_status": status,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }


def normalize_fraction(value):
    """
    Convert fractional inch values into decimal representation.

    Examples:
        1/2 -> 0.5
        1/4 -> 0.25

    This function is only used for nominal_size,
    where the extracted value is known to represent inches.
    """

    value = str(value).strip()

    if "/" in value:
        try:
            return str(float(Fraction(value)))
        except (ValueError, ZeroDivisionError):
            return value

    try:
        return str(float(value))
    except ValueError:
        return value


def get_source_text(raw_description, normalized_description):
    """
    Retain original description for extraction wherever possible.

    The normalized description is also included because
    normalization may make some patterns easier to detect.
    """

    raw = clean_text(raw_description)
    normalized = clean_text(normalized_description)

    return raw, normalized, f"{raw} {normalized}"


# ============================================================
# 4. CATEGORY-SPECIFIC ATTRIBUTE EXTRACTION
# ============================================================

def extract_bearings(text):

    attributes = {}

    # Example: 6206-2RS, 6206 2RS1, 6206-ZZ
    designation = extract_first(
        r"\b(\d{4,5}[\s-]?(?:2RS1?|ZZ|RS|Z|2Z))\b",
        text,
    )

    if designation:
        designation = re.sub(r"\s+", "-", designation)
        designation = designation.replace("--", "-")

    attributes["bearing_designation"] = (
        designation,
        designation,
        "STRING",
        None,
    )

    seal_type = extract_first(
        r"\b(2RS1?|ZZ|2Z|RS|2RS)\b",
        text,
    )

    attributes["seal_type"] = (
        seal_type,
        seal_type,
        "STRING",
        None,
    )

    return attributes


def extract_valves(text):

    attributes = {}

    valve_type = (
        "BALL VALVE"
        if "BALL VALVE" in text or "VALVE BALL" in text
        else None
    )

    attributes["valve_type"] = (
        valve_type,
        valve_type,
        "STRING",
        None,
    )

    # Material
    if re.search(r"\b(SS304|SS316|SS|STAINLESS)\b", text):
        material = "STAINLESS STEEL"
    else:
        material = None

    attributes["material"] = (
        material,
        material,
        "STRING",
        None,
    )

    # Supports 1/2 IN, 0.5 IN and 1/2 BALL.
    size = extract_first(
        r"\b(\d+\s*/\s*\d+|\d+(?:\.\d+)?)\s*(?:INCH(?:ES)?|IN\b|BALL\b)",
        text,
    )

    if size:
        size = re.sub(r"\s+", "", size)
        normalized_size = normalize_fraction(size)
    else:
        normalized_size = None

    attributes["nominal_size"] = (
        size,
        normalized_size,
        "DECIMAL",
        "IN",
    )

    pressure = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*PSI\b",
        text,
    )

    attributes["pressure_rating"] = (
        pressure,
        pressure,
        "DECIMAL",
        "PSI",
    )

    return attributes


def extract_transformers(text):

    attributes = {}

    # Supports both English and Chinese-adjacent descriptions:
    # AC110V转DC24V and AC 110V TO DC 24V.

    input_voltage = extract_first(
        r"\bAC\s*(\d+(?:\.\d+)?)\s*V?\b",
        text,
    )

    output_voltage = extract_first(
        r"\bDC\s*(\d+(?:\.\d+)?)\s*V?\b",
        text,
    )

    power = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*W\b",
        text,
    )

    attributes["input_voltage"] = (
        input_voltage,
        input_voltage,
        "DECIMAL",
        "V AC",
    )

    attributes["output_voltage"] = (
        output_voltage,
        output_voltage,
        "DECIMAL",
        "V DC",
    )

    attributes["power_rating"] = (
        power,
        power,
        "DECIMAL",
        "W",
    )

    return attributes


def extract_pneumatics(text):

    attributes = {}

    equipment_type = (
        "AIR LUBRICATOR"
        if "LUBRICATOR" in text
        else None
    )

    attributes["equipment_type"] = (
        equipment_type,
        equipment_type,
        "STRING",
        None,
    )

    # Examples: 1/4 NPT and 1/4 IN
    connection_size = extract_first(
        r"\b(\d+\s*/\s*\d+|\d+(?:\.\d+)?)\s*(?=NPT\b|IN\b)",
        text,
    )

    if connection_size:
        connection_size = re.sub(r"\s+", "", connection_size)

    attributes["connection_size"] = (
        connection_size,
        normalize_fraction(connection_size) if connection_size else None,
        "DECIMAL",
        "IN",
    )

    connection_standard = extract_first(
        r"\b(NPT|BSPT|BSPP)\b",
        text,
    )

    attributes["connection_standard"] = (
        connection_standard,
        connection_standard,
        "STRING",
        None,
    )

    pressure = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*PSI\b",
        text,
    )

    attributes["pressure_rating"] = (
        pressure,
        pressure,
        "DECIMAL",
        "PSI",
    )

    return attributes


def extract_fasteners(text):

    attributes = {}

    fastener_type = (
        "HEX BOLT"
        if "BOLT" in text
        else None
    )

    attributes["fastener_type"] = (
        fastener_type,
        fastener_type,
        "STRING",
        None,
    )

    # Thread size: M8, M10, etc.
    # Avoid treating the complete M8X30 as the thread size.

    thread_size = extract_first(
        r"\bM\s*(\d+)\s*X",
        text,
    )

    attributes["thread_size"] = (
        thread_size,
        thread_size,
        "DECIMAL",
        "MM",
    )

    # Length: M8X30 or M8 X 30.
    length = extract_first(
        r"\bM\s*\d+\s*X\s*(\d+(?:\.\d+)?)\b",
        text,
    )

    attributes["length"] = (
        length,
        length,
        "DECIMAL",
        "MM",
    )

    # --------------------------------------------------------
    # CORRECTION 1:
    # Recognize A2-70 even after normalization changes it
    # into A2 70.
    # --------------------------------------------------------

    stainless_grade = extract_first(
        r"\b(A[24]\s*-?\s*70)\b",
        text,
    )

    stainless_grade = (
        re.sub(r"\s+", "-", stainless_grade)
        if stainless_grade
        else None
    )

    if stainless_grade or re.search(
        r"\b(SS304|SS316|STAINLESS|A2\s*-?\s*70|A4\s*-?\s*70)\b",
        text,
    ):
        material = "STAINLESS STEEL"

    elif re.search(r"\bZINC\s*PLATED\b", text):
        material = "STEEL"

    else:
        material = None

    attributes["material"] = (
        material,
        material,
        "STRING",
        None,
    )

    coating = (
        "ZINC PLATED"
        if re.search(r"\bZINC\s*PLATED\b", text)
        else None
    )

    attributes["coating"] = (
        coating,
        coating,
        "STRING",
        None,
    )

    # Recognize A2-70, A4-70, 8.8, 10.9 and 12.9.
    strength_grade = extract_first(
        r"\b(A[24]\s*-?\s*70|8\.8|10\.9|12\.9)\b",
        text,
    )

    if strength_grade:
        strength_grade = re.sub(
            r"\s+",
            "-",
            strength_grade,
        )

    attributes["strength_grade"] = (
        strength_grade,
        strength_grade,
        "STRING",
        None,
    )

    return attributes


def extract_pumps(text):

    attributes = {}

    pump_type = (
        "HYDRAULIC PUMP"
        if "PUMP" in text
        else None
    )

    attributes["pump_type"] = (
        pump_type,
        pump_type,
        "STRING",
        None,
    )

    flow_rate = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*(?:LPM|L/MIN|LITRE/MIN)\b",
        text,
    )

    attributes["flow_rate"] = (
        flow_rate,
        flow_rate,
        "DECIMAL",
        "L/MIN",
    )

    pressure = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*BAR\b",
        text,
    )

    attributes["pressure_rating"] = (
        pressure,
        pressure,
        "DECIMAL",
        "BAR",
    )

    return attributes


def extract_ppe(text):

    attributes = {}

    product_type = (
        "GLOVES"
        if "GLOVE" in text
        else None
    )

    attributes["product_type"] = (
        product_type,
        product_type,
        "STRING",
        None,
    )

    material = (
        "NITRILE"
        if "NITRILE" in text
        else None
    )

    attributes["material"] = (
        material,
        material,
        "STRING",
        None,
    )

    color = (
        "BLUE"
        if "BLUE" in text
        else None
    )

    attributes["color"] = (
        color,
        color,
        "STRING",
        None,
    )

    size = extract_first(
        r"\b(SMALL|MEDIUM|LARGE|XL|XXL)\b",
        text,
    )

    attributes["size"] = (
        size,
        size,
        "STRING",
        None,
    )

    return attributes


def extract_cables(text):

    attributes = {}

    cable_type = (
        "ELECTRICAL CABLE"
        if "CABLE" in text
        else None
    )

    attributes["cable_type"] = (
        cable_type,
        cable_type,
        "STRING",
        None,
    )

    # Examples: 3C, 3 CORE.
    core_count = extract_first(
        r"\b(\d+)\s*(?:C\b|CORE(?:S)?\b)",
        text,
    )

    attributes["core_count"] = (
        core_count,
        core_count,
        "INTEGER",
        None,
    )

    # Examples: 2.5 SQMM, 4 SQMM.
    cross_section = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*(?:SQMM|MM2|MM²)\b",
        text,
    )

    attributes["cross_section"] = (
        cross_section,
        cross_section,
        "DECIMAL",
        "MM2",
    )

    # Examples: 100M, 100 MTR.
    length = extract_first(
        r"\b(\d+(?:\.\d+)?)\s*(?:MTR|METRE|METER|M)\b",
        text,
    )

    attributes["length"] = (
        length,
        length,
        "DECIMAL",
        "M",
    )

    return attributes


# ============================================================
# 5. EXTRACTION ROUTER
# ============================================================

EXTRACTION_FUNCTIONS = {
    "BEARINGS": extract_bearings,
    "VALVES": extract_valves,
    "TRANSFORMER": extract_transformers,
    "PNEUMATICS": extract_pneumatics,
    "FASTENERS": extract_fasteners,
    "PUMPS": extract_pumps,
    "PPE": extract_ppe,
    "CABLE": extract_cables,
}


def extract_item_attributes(
    standardized_item_id,
    category,
    raw_description,
    normalized_description,
):
    """Extract category-specific attributes for one item."""

    category = clean_text(category)

    raw, normalized, combined_text = get_source_text(
        raw_description,
        normalized_description,
    )

    extraction_function = EXTRACTION_FUNCTIONS.get(category)

    expected_attributes = CATEGORY_ATTRIBUTES.get(category, [])

    if extraction_function:
        extracted = extraction_function(combined_text)
    else:
        extracted = {}

    records = []

    for attribute_name in expected_attributes:

        result = extracted.get(attribute_name)

        if result:
            value, normalized_value, data_type, unit = result
        else:
            value = None
            normalized_value = None
            data_type = "STRING"
            unit = None

        records.append(
            make_attribute(
                standardized_item_id=standardized_item_id,
                attribute_name=attribute_name,
                value=value,
                normalized_value=normalized_value,
                data_type=data_type,
                unit=unit,
                extraction_source="RAW_AND_NORMALIZED_DESCRIPTION",
            )
        )

        # Store the unit separately as metadata.
        records[-1]["unit"] = unit

    return records


# ============================================================
# 6. MAIN PIPELINE
# ============================================================

def main():

    print("Starting attribute extraction...")

    # Read source data.
    bronze_df = pd.read_csv(
        BRONZE_FILE,
        dtype=str,
    )

    silver_df = pd.read_csv(
        SILVER_FILE,
        dtype=str,
    )

    # Required columns.
    required_bronze = [
        "source_record_id",
        "raw_description",
    ]

    required_silver = [
        "standardized_item_id",
        "source_record_id",
        "normalized_description",
        "normalized_category",
    ]

    for column in required_bronze:
        if column not in bronze_df.columns:
            raise ValueError(
                f"Missing Bronze column: {column}"
            )

    for column in required_silver:
        if column not in silver_df.columns:
            raise ValueError(
                f"Missing Silver column: {column}"
            )

    # Attach the original description to the Silver records.
    merged_df = silver_df.merge(
        bronze_df[
            [
                "source_record_id",
                "raw_description",
            ]
        ],
        on="source_record_id",
        how="left",
        validate="one_to_one",
    )

    if merged_df["raw_description"].isna().any():
        raise ValueError(
            "Some Silver records do not have a corresponding Bronze description."
        )

    all_records = []

    for _, row in merged_df.iterrows():

        records = extract_item_attributes(
            standardized_item_id=row["standardized_item_id"],
            category=row["normalized_category"],
            raw_description=row["raw_description"],
            normalized_description=row["normalized_description"],
        )

        all_records.extend(records)

    attribute_df = pd.DataFrame(all_records)

    # Ensure output directory exists.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save output.
    attribute_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # 7. VALIDATION
    # ========================================================

    print("\nATTRIBUTE EXTRACTION COMPLETED")

    print("-" * 50)

    print(f"Source items: {len(merged_df)}")
    print(f"Attribute records: {len(attribute_df)}")

    print("\nAttribute status distribution:")

    print(
        attribute_df["attribute_status"]
        .value_counts()
    )

    print("\nCategory-wise attribute counts:")

    print(
        attribute_df.groupby("attribute_name")
        .size()
        .sort_values(ascending=False)
    )

    print("\nValidation: Fastener A2-70")

    fastener_check = attribute_df[
        (
            attribute_df["standardized_item_id"]
            == "STD-000013"
        )
        &
        (
            attribute_df["attribute_name"].isin(
                [
                    "material",
                    "strength_grade",
                    "thread_size",
                    "length",
                ]
            )
        )
    ]

    print(
        fastener_check[
            [
                "standardized_item_id",
                "attribute_name",
                "attribute_value",
                "normalized_value",
                "unit",
                "attribute_status",
            ]
        ].to_string(index=False)
    )

    print("\nValidation: Valve nominal sizes")

    valve_check = attribute_df[
        (
            attribute_df["attribute_name"]
            == "nominal_size"
        )
    ]

    print(
        valve_check[
            [
                "standardized_item_id",
                "attribute_value",
                "normalized_value",
                "unit",
                "attribute_status",
            ]
        ].to_string(index=False)
    )

    print("\nValidation: Transformer voltage")

    transformer_check = attribute_df[
        (
            attribute_df["standardized_item_id"]
            == "STD-000008"
        )
        &
        (
            attribute_df["attribute_name"].isin(
                [
                    "input_voltage",
                    "output_voltage",
                    "power_rating",
                ]
            )
        )
    ]

    print(
        transformer_check[
            [
                "attribute_name",
                "attribute_value",
                "normalized_value",
                "unit",
                "attribute_status",
            ]
        ].to_string(index=False)
    )

    print("\nOutput saved to:")

    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
