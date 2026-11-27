
import pandas as pd

from src.matching.attribute_comparison import (
    build_attribute_lookup,
    compare_attribute,
    compare_candidate_pairs,
    make_matching_decisions,
)


# ---------------------------------------------------------
# 1. TEST DATA HELPERS
# ---------------------------------------------------------

def make_attribute_rows(item_id, attributes):
    """
    Create attribute records for one item.

    Format:
    {
        "attribute_name": (value, unit, status)
    }
    """
    rows = []

    for index, (name, details) in enumerate(attributes.items()):
        value, unit, status = details

        rows.append({
            "attribute_value_id": f"AV-{item_id}-{index}",
            "standardized_item_id": item_id,
            "attribute_name": name,
            "attribute_value": value,
            "normalized_value": value,
            "unit": unit,
            "extraction_method": "TEST",
            "confidence_score": 1.0,
            "attribute_status": status,
        })

    return rows


def evaluate_pair(
    category,
    attributes_a,
    attributes_b,
    manufacturer_a=None,
    manufacturer_b=None,
    mpn_a=None,
    mpn_b=None,
    exact_identifier_match=False,
    extra_candidate_fields=None,
):
    """
    Run a synthetic item pair through the actual
    attribute comparison and matching decision functions.
    """

    item_a = "STD-TEST-A"
    item_b = "STD-TEST-B"

    candidate = {
        "candidate_id": "CAND-TEST-001",
        "matching_run_id": "RUN-TEST-001",
        "standardized_item_id_a": item_a,
        "standardized_item_id_b": item_b,
        "normalized_category": category,
        "manufacturer_a": manufacturer_a,
        "manufacturer_b": manufacturer_b,
        "mpn_a": mpn_a,
        "mpn_b": mpn_b,
        "exact_manufacturer_mpn_match": exact_identifier_match,
        "candidate_generation_method": "SYNTHETIC_TEST",
    }

    if extra_candidate_fields:
        candidate.update(extra_candidate_fields)

    candidates = pd.DataFrame([candidate])

    attribute_rows = (
        make_attribute_rows(item_a, attributes_a)
        + make_attribute_rows(item_b, attributes_b)
    )

    # Preserve the expected schema even when there are no attributes.
    attribute_columns = [
        "attribute_value_id",
        "standardized_item_id",
        "attribute_name",
        "attribute_value",
        "normalized_value",
        "unit",
        "extraction_method",
        "confidence_score",
        "attribute_status",
    ]

    attributes = pd.DataFrame(
        attribute_rows,
        columns=attribute_columns,
    )

    attribute_lookup = build_attribute_lookup(attributes)

    comparisons = compare_candidate_pairs(
        candidates,
        attribute_lookup,
    )

    decisions = make_matching_decisions(
        candidates,
        comparisons,
    )

    return comparisons, decisions.iloc[0]


# ---------------------------------------------------------
# 2. TRANSFORMER TESTS
# ---------------------------------------------------------

def test_same_mpn_but_different_transformer_voltage_is_rejected():

    attributes_a = {
        "input_voltage": ("110", "V", "EXTRACTED"),
        "output_voltage": ("24", "V", "EXTRACTED"),
        "power_rating": ("100", "W", "EXTRACTED"),
    }

    attributes_b = {
        "input_voltage": ("220", "V", "EXTRACTED"),
        "output_voltage": ("24", "V", "EXTRACTED"),
        "power_rating": ("100", "W", "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "TRANSFORMER",
        attributes_a,
        attributes_b,
        manufacturer_a="ABC",
        manufacturer_b="ABC",
        mpn_a="TR-100",
        mpn_b="TR-100",
        exact_identifier_match=True,
    )

    assert decision["matching_decision"] == "REJECT_MATCH"


# ---------------------------------------------------------
# 3. VALVE TESTS
# ---------------------------------------------------------

def test_same_description_but_different_material_is_rejected():

    attributes_a = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    attributes_b = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("CARBON STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "VALVES",
        attributes_a,
        attributes_b,
    )

    assert decision["matching_decision"] == "REJECT_MATCH"


def test_missing_critical_pressure_rating_requires_review():

    attributes_a = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    attributes_b = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "VALVES",
        attributes_a,
        attributes_b,
    )

    assert decision["matching_decision"] == "MANUAL_REVIEW"
    assert decision["unknown_attribute_count"] > 0


def test_conflicting_manufacturer_prevents_automatic_match():

    attributes = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "VALVES",
        attributes,
        attributes,
        manufacturer_a="MANUFACTURER_A",
        manufacturer_b="MANUFACTURER_B",
        mpn_a="VALVE-100",
        mpn_b="VALVE-100",
    )

    assert decision["identifier_conflict"] == True
    assert decision["matching_decision"] == "MANUAL_REVIEW"


def test_different_packaging_does_not_change_product_attribute_match():

    attributes = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "VALVES",
        attributes,
        attributes,
        extra_candidate_fields={
            "uom_a": "BOX",
            "uom_b": "EA",
            "pack_a": 100,
            "pack_b": 1,
        },
    )

    assert decision["matching_decision"] == "AUTO_MATCH"


# ---------------------------------------------------------
# 4. BEARING TESTS
# ---------------------------------------------------------

def test_bearing_2rs_and_2rs1_requires_manual_review():

    attributes_a = {
        "bearing_designation": ("6206-2RS", None, "EXTRACTED"),
        "seal_type": ("2RS", None, "EXTRACTED"),
    }

    attributes_b = {
        "bearing_designation": ("6206-2RS1", None, "EXTRACTED"),
        "seal_type": ("2RS1", None, "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "BEARINGS",
        attributes_a,
        attributes_b,
    )

    assert decision["matching_decision"] == "MANUAL_REVIEW"


def test_bearing_2rs_and_zz_is_rejected():

    attributes_a = {
        "bearing_designation": ("6206-2RS", None, "EXTRACTED"),
        "seal_type": ("2RS", None, "EXTRACTED"),
    }

    attributes_b = {
        "bearing_designation": ("6206-ZZ", None, "EXTRACTED"),
        "seal_type": ("ZZ", None, "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "BEARINGS",
        attributes_a,
        attributes_b,
    )

    assert decision["matching_decision"] == "REJECT_MATCH"


# ---------------------------------------------------------
# 5. UNIT CONVERSION AND COMPARISON TESTS
# ---------------------------------------------------------

def test_supported_length_unit_conversion_produces_match():

    attributes_a = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("1", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    attributes_b = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("25.4", "MM", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    comparisons, decision = evaluate_pair(
        "VALVES",
        attributes_a,
        attributes_b,
    )

    size_comparison = comparisons[
        comparisons["attribute_name"] == "nominal_size"
    ].iloc[0]

    assert size_comparison["comparison_status"] == "MATCH"
    assert decision["matching_decision"] == "AUTO_MATCH"


def test_missing_unit_on_one_side_returns_unknown():

    record_a = pd.Series({
        "attribute_status": "EXTRACTED",
        "normalized_value": "1",
        "unit": None,
    })

    record_b = pd.Series({
        "attribute_status": "EXTRACTED",
        "normalized_value": "1",
        "unit": "IN",
    })

    result = compare_attribute(
        record_a,
        record_b,
        "nominal_size",
    )

    assert result == "UNKNOWN"


def test_unreliable_extraction_status_returns_unknown():

    record_a = pd.Series({
        "attribute_status": "EXTRACTED",
        "normalized_value": "600",
        "unit": "PSI",
    })

    record_b = pd.Series({
        "attribute_status": "NOT_STATED",
        "normalized_value": "600",
        "unit": "PSI",
    })

    result = compare_attribute(
        record_a,
        record_b,
        "pressure_rating",
    )

    assert result == "UNKNOWN"


# ---------------------------------------------------------
# 6. GENERAL DECISION ENGINE TESTS
# ---------------------------------------------------------

def test_unconfigured_category_requires_manual_review():

    _, decision = evaluate_pair(
        "UNCONFIGURED_CATEGORY",
        {},
        {},
    )

    assert decision["matching_decision"] == "MANUAL_REVIEW"


def test_matching_decision_values_are_valid():

    attributes = {
        "valve_type": ("BALL", None, "EXTRACTED"),
        "material": ("STAINLESS STEEL", None, "EXTRACTED"),
        "nominal_size": ("0.5", "IN", "EXTRACTED"),
        "pressure_rating": ("600", "PSI", "EXTRACTED"),
    }

    _, decision = evaluate_pair(
        "VALVES",
        attributes,
        attributes,
    )

    assert decision["matching_decision"] in {
        "AUTO_MATCH",
        "REJECT_MATCH",
        "MANUAL_REVIEW",
    }
