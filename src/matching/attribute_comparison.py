
from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import re

import pandas as pd


# ---------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CANDIDATE_FILE = (
    PROJECT_ROOT / "data" / "processed" / "item_candidate_pairs.csv"
)

ATTRIBUTE_FILE = (
    PROJECT_ROOT / "data" / "processed" / "item_attribute_value.csv"
)

COMPARISON_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "item_attribute_comparison.csv"
)

DECISION_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "item_matching_decisions.csv"
)


# Critical attributes required to assess exact equivalence.
# These are category-specific, not universal.

CRITICAL_ATTRIBUTES = {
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


# A mismatch in these attributes is not sufficient by itself
# to reject a bearing match. It requires further assessment.
#
# The special 2RS/ZZ rule below overrides this for clearly
# different sealing configurations.

MANUAL_REVIEW_MISMATCHES = {
    ("BEARINGS", "bearing_designation"),
    ("BEARINGS", "seal_type"),
}


# ---------------------------------------------------------
# 2. INPUT VALIDATION
# ---------------------------------------------------------

CANDIDATE_REQUIRED_COLUMNS = {
    "candidate_id",
    "matching_run_id",
    "standardized_item_id_a",
    "standardized_item_id_b",
    "normalized_category",
    "manufacturer_a",
    "manufacturer_b",
    "mpn_a",
    "mpn_b",
    "exact_manufacturer_mpn_match",
    "candidate_generation_method",
}

ATTRIBUTE_REQUIRED_COLUMNS = {
    "attribute_value_id",
    "standardized_item_id",
    "attribute_name",
    "attribute_value",
    "normalized_value",
    "unit",
    "extraction_method",
    "confidence_score",
    "attribute_status",
}


def validate_columns(df, required_columns, file_name):
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{file_name} is missing required columns: "
            f"{sorted(missing)}"
        )


def load_inputs():

    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Candidate file not found: {CANDIDATE_FILE}"
        )

    if not ATTRIBUTE_FILE.exists():
        raise FileNotFoundError(
            f"Attribute file not found: {ATTRIBUTE_FILE}"
        )

    candidates = pd.read_csv(
        CANDIDATE_FILE,
        encoding="utf-8-sig"
    )

    attributes = pd.read_csv(
        ATTRIBUTE_FILE,
        encoding="utf-8-sig"
    )

    validate_columns(
        candidates,
        CANDIDATE_REQUIRED_COLUMNS,
        "item_candidate_pairs.csv"
    )

    validate_columns(
        attributes,
        ATTRIBUTE_REQUIRED_COLUMNS,
        "item_attribute_value.csv"
    )

    return candidates, attributes


# ---------------------------------------------------------
# 3. GENERAL CLEANING FUNCTIONS
# ---------------------------------------------------------

def is_missing(value):

    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass

    return str(value).strip() == ""


def clean_text(value):

    if is_missing(value):
        return None

    text = str(value).strip().upper()
    text = re.sub(r"\s+", " ", text)

    return text


def normalize_numeric_string(value):

    if is_missing(value):
        return None

    try:
        number = Decimal(str(value).strip())

        if number == number.to_integral_value():
            return str(int(number))

        return format(number.normalize(), "f")

    except (InvalidOperation, ValueError):
        return None


def normalize_unit(unit):

    if is_missing(unit):
        return None

    unit = clean_text(unit)

    aliases = {
        "INCH": "IN",
        "INCHES": "IN",
        '"': "IN",
        "MM": "MM",
        "MILLIMETER": "MM",
        "MILLIMETERS": "MM",
        "L/MIN": "LPM",
        "LITRE/MIN": "LPM",
        "LITER/MIN": "LPM",
        "MM2": "SQMM",
        "MM^2": "SQMM",
        "SQ.MM": "SQMM",
        "WATT": "W",
        "WATTS": "W",
        "VOLTS": "V",
        "VOLT": "V",
        "KILOVOLT": "KV",
        "KILOVOLTS": "KV",
        "METRE": "M",
        "METER": "M",
        "METERS": "M",
        "METRES": "M",
    }

    return aliases.get(unit, unit)


# ---------------------------------------------------------
# 4. ATTRIBUTE LOOKUP
# ---------------------------------------------------------

def build_attribute_lookup(attributes):

    lookup = {}

    attributes = attributes.copy()

    attributes["standardized_item_id"] = (
        attributes["standardized_item_id"].astype(str).str.strip()
    )

    attributes["attribute_name"] = (
        attributes["attribute_name"].astype(str).str.strip()
    )

    # Prefer extracted records and then higher-confidence records
    attributes["_is_extracted"] = (
        attributes["attribute_status"]
        .astype(str)
        .str.upper()
        .eq("EXTRACTED")
    )

    attributes["_confidence"] = pd.to_numeric(
        attributes["confidence_score"],
        errors="coerce"
    ).fillna(-1)

    attributes = attributes.sort_values(
        by=["_is_extracted", "_confidence"],
        ascending=[False, False]
    )

    for _, row in attributes.iterrows():

        key = (
            str(row["standardized_item_id"]),
            str(row["attribute_name"])
        )

        # Keep the best available record for each item/attribute
        if key not in lookup:
            lookup[key] = row

    return lookup


def get_attribute_record(lookup, item_id, attribute_name):

    key = (str(item_id), str(attribute_name))

    return lookup.get(key)


# ---------------------------------------------------------
# 5. VALUE COMPARISON
# ---------------------------------------------------------

# Convert supported units to a common basis before comparing.
# Conversion is only performed within the same dimension.

UNIT_CONVERSIONS = {
    "LENGTH": {
        "MM": 1.0,
        "IN": 25.4,
        "M": 1000.0,
    },
    "PRESSURE": {
        "PSI": 1.0,
        "BAR": 14.5037738,
    },
    "FLOW": {
        "LPM": 1.0,
    },
    "AREA": {
        "SQMM": 1.0,
    },
    "POWER": {
        "W": 1.0,
        "KW": 1000.0,
    },
    "VOLTAGE": {
        "V": 1.0,
        "KV": 1000.0,
    },
}

ATTRIBUTE_DIMENSIONS = {
    "nominal_size": "LENGTH",
    "connection_size": "LENGTH",
    "thread_size": "LENGTH",
    "length": "LENGTH",
    "pressure_rating": "PRESSURE",
    "flow_rate": "FLOW",
    "cross_section": "AREA",
    "power_rating": "POWER",
    "input_voltage": "VOLTAGE",
    "output_voltage": "VOLTAGE",
}


def get_comparable_numeric_value(value, unit, attribute_name):

    numeric_value = normalize_numeric_string(value)

    if numeric_value is None:
        return None

    unit = normalize_unit(unit)
    dimension = ATTRIBUTE_DIMENSIONS.get(attribute_name)

    if dimension is None or unit is None:
        return None

    conversion_map = UNIT_CONVERSIONS.get(dimension, {})

    if unit not in conversion_map:
        return None

    return (
        float(numeric_value) * conversion_map[unit]
    )


def compare_attribute(record_a, record_b, attribute_name):

    # Missing attribute record
    if record_a is None or record_b is None:
        return "UNKNOWN"

    status_a = clean_text(record_a["attribute_status"])
    status_b = clean_text(record_b["attribute_status"])

    # Only extracted attributes are considered usable evidence
    if status_a != "EXTRACTED" or status_b != "EXTRACTED":
        return "UNKNOWN"

    value_a = record_a["normalized_value"]
    value_b = record_b["normalized_value"]

    if is_missing(value_a) or is_missing(value_b):
        return "UNKNOWN"

    unit_a = normalize_unit(record_a["unit"])
    unit_b = normalize_unit(record_b["unit"])

    # A unit is present on only one side.
    # Do not assume that the values are directly comparable.
    if bool(unit_a) != bool(unit_b):
        return "UNKNOWN"

    # Numeric comparison with supported unit conversion
    numeric_a = get_comparable_numeric_value(
        value_a,
        unit_a,
        attribute_name
    )

    numeric_b = get_comparable_numeric_value(
        value_b,
        unit_b,
        attribute_name
    )

    if numeric_a is not None and numeric_b is not None:

        if abs(numeric_a - numeric_b) <= 0.000001:
            return "MATCH"

        return "MISMATCH"

    # If both units exist but differ and cannot be converted,
    # do not make an unsafe comparison.
    if unit_a and unit_b and unit_a != unit_b:
        return "UNKNOWN"

    normalized_a = clean_text(value_a)
    normalized_b = clean_text(value_b)

    if normalized_a == normalized_b:
        return "MATCH"

    return "MISMATCH"


# ---------------------------------------------------------
# 6. ATTRIBUTE COMPARISON FOR EACH CANDIDATE
# ---------------------------------------------------------


def compare_candidate_pairs(candidates, attribute_lookup):

    comparison_rows = []

    for _, candidate in candidates.iterrows():

        candidate_id = candidate["candidate_id"]

        item_a = str(candidate["standardized_item_id_a"])
        item_b = str(candidate["standardized_item_id_b"])

        category = clean_text(candidate["normalized_category"])

        critical_attributes = CRITICAL_ATTRIBUTES.get(
            category,
            []
        )

        for attribute_name in critical_attributes:

            record_a = get_attribute_record(
                attribute_lookup,
                item_a,
                attribute_name
            )

            record_b = get_attribute_record(
                attribute_lookup,
                item_b,
                attribute_name
            )

            comparison_status = compare_attribute(
                record_a,
                record_b,
                attribute_name
            )

            comparison_rows.append({

                "candidate_id": candidate_id,
                "standardized_item_id_a": item_a,
                "standardized_item_id_b": item_b,
                "normalized_category": category,

                "attribute_name": attribute_name,

                "attribute_value_a": (
                    record_a["attribute_value"]
                    if record_a is not None else None
                ),

                "attribute_value_b": (
                    record_b["attribute_value"]
                    if record_b is not None else None
                ),

                "normalized_value_a": (
                    record_a["normalized_value"]
                    if record_a is not None else None
                ),

                "normalized_value_b": (
                    record_b["normalized_value"]
                    if record_b is not None else None
                ),

                "unit_a": (
                    record_a["unit"]
                    if record_a is not None else None
                ),

                "unit_b": (
                    record_b["unit"]
                    if record_b is not None else None
                ),

                "status_a": (
                    record_a["attribute_status"]
                    if record_a is not None else "MISSING_RECORD"
                ),

                "status_b": (
                    record_b["attribute_status"]
                    if record_b is not None else "MISSING_RECORD"
                ),

                "comparison_status": comparison_status,

            })

    # Preserve the schema even when no comparisons are generated.
    comparison_columns = [
        "candidate_id",
        "standardized_item_id_a",
        "standardized_item_id_b",
        "normalized_category",
        "attribute_name",
        "attribute_value_a",
        "attribute_value_b",
        "normalized_value_a",
        "normalized_value_b",
        "unit_a",
        "unit_b",
        "status_a",
        "status_b",
        "comparison_status",
    ]

    return pd.DataFrame(
        comparison_rows,
        columns=comparison_columns
    )



# ---------------------------------------------------------
# 7. IDENTIFIER MATCH VALIDATION
# ---------------------------------------------------------

def parse_boolean(value):

    if isinstance(value, bool):
        return value

    if is_missing(value):
        return False

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y"
    }


def has_conflicting_identifiers(candidate):

    manufacturer_a = clean_text(candidate["manufacturer_a"])
    manufacturer_b = clean_text(candidate["manufacturer_b"])

    mpn_a = clean_text(candidate["mpn_a"])
    mpn_b = clean_text(candidate["mpn_b"])

    # Compare identifiers only when both sides have values.
    manufacturer_conflict = (
        manufacturer_a is not None
        and manufacturer_b is not None
        and manufacturer_a != manufacturer_b
    )

    mpn_conflict = (
        mpn_a is not None
        and mpn_b is not None
        and mpn_a != mpn_b
    )

    return manufacturer_conflict or mpn_conflict


# ---------------------------------------------------------
# 8. MATCHING DECISION ENGINE
# ---------------------------------------------------------

def get_bearing_seal_values(pair_comparisons):

    seal_rows = pair_comparisons[
        pair_comparisons["attribute_name"] == "seal_type"
    ]

    if seal_rows.empty:
        return None, None

    row = seal_rows.iloc[0]

    return (
        clean_text(row["normalized_value_a"]),
        clean_text(row["normalized_value_b"])
    )


def make_matching_decisions(candidates, comparisons):

    decision_rows = []

    for _, candidate in candidates.iterrows():

        candidate_id = candidate["candidate_id"]

        category = clean_text(candidate["normalized_category"])

        pair_comparisons = comparisons[
            comparisons["candidate_id"] == candidate_id
        ].copy()

        statuses = (
            pair_comparisons["comparison_status"].tolist()
        )

        match_attributes = pair_comparisons.loc[
            pair_comparisons["comparison_status"] == "MATCH",
            "attribute_name"
        ].tolist()

        mismatch_attributes = pair_comparisons.loc[
            pair_comparisons["comparison_status"] == "MISMATCH",
            "attribute_name"
        ].tolist()

        unknown_attributes = pair_comparisons.loc[
            pair_comparisons["comparison_status"] == "UNKNOWN",
            "attribute_name"
        ].tolist()

        critical_attributes = CRITICAL_ATTRIBUTES.get(
            category,
            []
        )

        # -------------------------------------------------
        # A. Category not configured
        # -------------------------------------------------

        if not critical_attributes:

            decision = "MANUAL_REVIEW"

            reason = (
                "No category-specific critical attribute rules "
                "are configured."
            )

        # -------------------------------------------------
        # B. Bearing-specific safeguards
        # -------------------------------------------------

        elif category == "BEARINGS":

            seal_a, seal_b = get_bearing_seal_values(
                pair_comparisons
            )

            # Different sealing configurations are treated
            # as a hard conflict.
            hard_bearing_conflict = (
                seal_a is not None
                and seal_b is not None
                and (
                    (seal_a == "ZZ" and seal_b in {"2RS", "2RS1"})
                    or
                    (seal_b == "ZZ" and seal_a in {"2RS", "2RS1"})
                )
            )

            if hard_bearing_conflict:

                decision = "REJECT_MATCH"

                reason = (
                    "Bearing sealing configurations conflict: "
                    f"{seal_a} versus {seal_b}."
                )

            elif mismatch_attributes:

                decision = "MANUAL_REVIEW"

                reason = (
                    "Bearing designation or seal configuration "
                    "differs. Further technical review is required."
                )

            elif unknown_attributes:

                decision = "MANUAL_REVIEW"

                reason = (
                    "One or more critical bearing attributes "
                    "could not be compared."
                )

            elif len(match_attributes) == len(critical_attributes):

                decision = "AUTO_MATCH"

                reason = (
                    "All configured critical bearing attributes "
                    "match and no critical conflicts were detected."
                )

            else:

                decision = "MANUAL_REVIEW"

                reason = (
                    "Insufficient attribute evidence for "
                    "automatic bearing equivalence."
                )

        # -------------------------------------------------
        # C. Other categories
        # -------------------------------------------------

        else:

            hard_mismatches = [
                attribute
                for attribute in mismatch_attributes
                if (
                    category,
                    attribute
                ) not in MANUAL_REVIEW_MISMATCHES
            ]

            soft_mismatches = [
                attribute
                for attribute in mismatch_attributes
                if (
                    category,
                    attribute
                ) in MANUAL_REVIEW_MISMATCHES
            ]

            if hard_mismatches:

                decision = "REJECT_MATCH"

                reason = (
                    "Critical attribute conflict detected: "
                    + ", ".join(hard_mismatches)
                )

            elif soft_mismatches:

                decision = "MANUAL_REVIEW"

                reason = (
                    "Attribute differences require technical "
                    "assessment: "
                    + ", ".join(soft_mismatches)
                )

            elif unknown_attributes:

                decision = "MANUAL_REVIEW"

                reason = (
                    "One or more critical attributes are missing "
                    "or have not been reliably extracted: "
                    + ", ".join(unknown_attributes)
                )

            elif len(match_attributes) == len(critical_attributes):

                decision = "AUTO_MATCH"

                reason = (
                    "All configured critical attributes match "
                    "with no detected critical conflicts."
                )

            else:

                decision = "MANUAL_REVIEW"

                reason = (
                    "Insufficient attribute evidence to approve "
                    "automatic equivalence."
                )

        # -------------------------------------------------
        # D. Identifier conflict safeguard
        # -------------------------------------------------

        identifier_conflict = has_conflicting_identifiers(
            candidate
        )

        if identifier_conflict and decision == "AUTO_MATCH":

            decision = "MANUAL_REVIEW"

            reason = (
                reason
                + " Manufacturer or MPN identifiers differ; "
                  "manual verification is required."
            )

        exact_identifier_match = parse_boolean(
            candidate["exact_manufacturer_mpn_match"]
        )

        decision_rows.append({

            "candidate_id": candidate_id,
            "matching_run_id": candidate["matching_run_id"],

            "standardized_item_id_a": (
                candidate["standardized_item_id_a"]
            ),

            "standardized_item_id_b": (
                candidate["standardized_item_id_b"]
            ),

            "normalized_category": category,

            "exact_manufacturer_mpn_match": exact_identifier_match,

            "identifier_conflict": identifier_conflict,

            "critical_attribute_count": len(critical_attributes),

            "matched_attribute_count": len(match_attributes),

            "mismatched_attribute_count": len(mismatch_attributes),

            "unknown_attribute_count": len(unknown_attributes),

            "matched_attributes": ", ".join(match_attributes),

            "mismatched_attributes": ", ".join(mismatch_attributes),

            "unknown_attributes": ", ".join(unknown_attributes),

            "matching_decision": decision,

            "decision_reason": reason,

            "decision_timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

        })

    return pd.DataFrame(decision_rows)


# ---------------------------------------------------------
# 9. MAIN EXECUTION
# ---------------------------------------------------------

def main():

    print("Loading input files...")

    candidates, attributes = load_inputs()

    print(f"Candidate pairs loaded: {len(candidates)}")
    print(f"Attribute records loaded: {len(attributes)}")

    print("\nBuilding attribute lookup...")

    attribute_lookup = build_attribute_lookup(attributes)

    print(f"Attribute lookup entries: {len(attribute_lookup)}")

    print("\nComparing critical attributes...")

    comparisons = compare_candidate_pairs(
        candidates,
        attribute_lookup
    )

    print(
        f"Attribute comparisons generated: {len(comparisons)}"
    )

    print("\nGenerating matching decisions...")

    decisions = make_matching_decisions(
        candidates,
        comparisons
    )

    # -----------------------------------------------------
    # Save outputs
    # -----------------------------------------------------

    COMPARISON_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    comparisons.to_csv(
        COMPARISON_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    decisions.to_csv(
        DECISION_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # Execution summary
    # -----------------------------------------------------

    print("\n" + "=" * 55)
    print("ATTRIBUTE COMPARISON SUMMARY")
    print("=" * 55)

    print(f"Candidate pairs: {len(candidates)}")
    print(f"Attribute comparisons: {len(comparisons)}")

    print("\nMatching decision distribution:")

    print(
        decisions["matching_decision"]
        .value_counts()
        .to_string()
    )

    print("\nGenerated files:")

    print(f"1. {COMPARISON_OUTPUT}")
    print(f"2. {DECISION_OUTPUT}")

    print("\nModule execution completed.")


if __name__ == "__main__":
    main()
