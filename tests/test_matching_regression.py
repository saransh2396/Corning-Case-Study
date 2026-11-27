
from pathlib import Path

import pandas as pd
import pytest


# =========================================================
# PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"

CANDIDATE_FILE = DATA_DIR / "item_candidate_pairs.csv"
DECISION_FILE = DATA_DIR / "item_matching_decisions.csv"


# =========================================================
# LOAD ACTUAL PIPELINE OUTPUTS
# =========================================================

@pytest.fixture(scope="module")
def matching_data():

    candidates = pd.read_csv(CANDIDATE_FILE)
    decisions = pd.read_csv(DECISION_FILE)

    candidate_columns = {
        "candidate_id",
        "standardized_item_id_a",
        "standardized_item_id_b",
    }

    decision_columns = {
        "candidate_id",
        "matching_decision",
        "identifier_conflict",
        "mismatched_attribute_count",
        "unknown_attribute_count",
    }

    assert candidate_columns.issubset(candidates.columns), (
        f"Missing candidate columns: "
        f"{candidate_columns - set(candidates.columns)}"
    )

    assert decision_columns.issubset(decisions.columns), (
        f"Missing decision columns: "
        f"{decision_columns - set(decisions.columns)}"
    )

    # Select only decision-specific fields.
    # Item identifiers remain sourced from candidates.
    decision_fields = [
        "candidate_id",
        "matching_decision",
        "identifier_conflict",
        "mismatched_attribute_count",
        "unknown_attribute_count",
    ]

    decisions_subset = decisions[decision_fields].copy()

    merged = candidates.merge(
        decisions_subset,
        on="candidate_id",
        how="left",
        validate="one_to_one"
    )

    return merged


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def find_pair(df, item_a, item_b):

    mask = (
        (
            (df["standardized_item_id_a"] == item_a)
            & (df["standardized_item_id_b"] == item_b)
        )
        |
        (
            (df["standardized_item_id_a"] == item_b)
            & (df["standardized_item_id_b"] == item_a)
        )
    )

    matches = df.loc[mask]

    assert len(matches) == 1, (
        f"Expected exactly one pair for {item_a} and {item_b}; "
        f"found {len(matches)}"
    )

    return matches.iloc[0]


def as_bool(value):

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


# =========================================================
# TEST 1: CANDIDATE-DECISION COVERAGE
# =========================================================

def test_every_candidate_has_a_decision(matching_data):

    assert matching_data["matching_decision"].notna().all()


def test_candidate_ids_are_unique(matching_data):

    assert matching_data["candidate_id"].is_unique


# =========================================================
# TEST 2: EXPECTED AUTOMATIC MATCHES
# =========================================================

@pytest.mark.parametrize(
    "item_a,item_b",
    [
        ("STD-000001", "STD-000002"),
        ("STD-000005", "STD-000006"),
    ]
)
def test_known_automatic_matches(
    matching_data,
    item_a,
    item_b
):

    row = find_pair(matching_data, item_a, item_b)

    assert row["matching_decision"] == "AUTO_MATCH"


# =========================================================
# TEST 3: CRITICAL TECHNICAL CONFLICTS
# =========================================================

@pytest.mark.parametrize(
    "item_a,item_b",
    [
        # Bearing: 2RS vs ZZ
        ("STD-000001", "STD-000004"),

        # Valve: 600 PSI vs 300 PSI
        ("STD-000005", "STD-000007"),

        # Fastener: stainless steel vs zinc plated
        ("STD-000012", "STD-000014"),

        # Cable: 2.5 vs 4 square mm
        ("STD-000019", "STD-000020"),
    ]
)
def test_critical_conflicts_are_rejected(
    matching_data,
    item_a,
    item_b
):

    row = find_pair(matching_data, item_a, item_b)

    assert row["matching_decision"] == "REJECT_MATCH"


# =========================================================
# TEST 4: UNCERTAIN ATTRIBUTES
# =========================================================

@pytest.mark.parametrize(
    "item_a,item_b",
    [
        # Pump: pressure rating requires confirmation
        ("STD-000015", "STD-000016"),

        # Pneumatic lubricator: incomplete specifications
        ("STD-000010", "STD-000011"),

        # PPE: size extraction initially incomplete
        ("STD-000017", "STD-000018"),

        # Bearing: 2RS vs 2RS1
        ("STD-000001", "STD-000003"),

        # Transformer: voltage evidence established through review
        ("STD-000008", "STD-000009"),
    ]
)
def test_uncertain_pairs_require_manual_review(
    matching_data,
    item_a,
    item_b
):

    row = find_pair(matching_data, item_a, item_b)

    assert row["matching_decision"] == "MANUAL_REVIEW"


# =========================================================
# TEST 5: NO AUTO MATCH WITH ATTRIBUTE MISMATCH
# =========================================================

def test_mismatched_attributes_cannot_auto_match(matching_data):

    mismatched = pd.to_numeric(
        matching_data["mismatched_attribute_count"],
        errors="coerce"
    ).fillna(0)

    auto_matches = matching_data[
        matching_data["matching_decision"] == "AUTO_MATCH"
    ]

    unsafe = auto_matches[
        mismatched.loc[auto_matches.index] > 0
    ]

    assert unsafe.empty, (
        "AUTO_MATCH contains mismatched attributes:\n"
        f"{unsafe.to_string(index=False)}"
    )


# =========================================================
# TEST 6: NO AUTO MATCH WITH UNKNOWN ATTRIBUTES
# =========================================================

def test_unknown_attributes_cannot_auto_match(matching_data):

    unknown = pd.to_numeric(
        matching_data["unknown_attribute_count"],
        errors="coerce"
    ).fillna(0)

    auto_matches = matching_data[
        matching_data["matching_decision"] == "AUTO_MATCH"
    ]

    unsafe = auto_matches[
        unknown.loc[auto_matches.index] > 0
    ]

    assert unsafe.empty, (
        "AUTO_MATCH contains unknown attributes:\n"
        f"{unsafe.to_string(index=False)}"
    )


# =========================================================
# TEST 7: IDENTIFIER CONFLICT SAFEGUARD
# =========================================================

def test_identifier_conflicts_cannot_auto_match(matching_data):

    conflicts = matching_data["identifier_conflict"].apply(as_bool)

    unsafe = matching_data[
        conflicts
        & (matching_data["matching_decision"] == "AUTO_MATCH")
    ]

    assert unsafe.empty, (
        "AUTO_MATCH contains an identifier conflict:\n"
        f"{unsafe.to_string(index=False)}"
    )


# =========================================================
# TEST 8: VALID DECISION VALUES
# =========================================================

def test_decision_values_are_valid(matching_data):

    allowed = {
        "AUTO_MATCH",
        "MANUAL_REVIEW",
        "REJECT_MATCH",
    }

    observed = set(
        matching_data["matching_decision"].dropna()
    )

    assert observed.issubset(allowed)


# =========================================================
# TEST 9: EXPECTED SAMPLE DECISION DISTRIBUTION
# =========================================================

def test_sample_decision_distribution(matching_data):

    distribution = (
        matching_data["matching_decision"]
        .value_counts()
        .to_dict()
    )

    assert distribution == {
        "REJECT_MATCH": 6,
        "MANUAL_REVIEW": 5,
        "AUTO_MATCH": 2,
    }
