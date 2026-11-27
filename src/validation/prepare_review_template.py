
from pathlib import Path

import pandas as pd


# =========================================================
# 1. PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

REVIEW_FILE = DATA_DIR / "item_review_queue.csv"
DECISION_FILE = DATA_DIR / "item_matching_decisions.csv"
CANDIDATE_FILE = DATA_DIR / "item_candidate_pairs.csv"

SILVER_FILE = DATA_DIR / "silver_item_standardized.csv"
BRONZE_FILE = DATA_DIR / "bronze_item_source.csv"

MASTER_FILE = DATA_DIR / "item_common_master.csv"
CROSSWALK_FILE = DATA_DIR / "item_crosswalk.csv"

OUTPUT_FILE = DATA_DIR / "review_decision_template.csv"


# =========================================================
# 2. LOAD AND VALIDATE
# =========================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def validate_columns(df, required, label):

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{label} is missing columns: {sorted(missing)}"
        )


def load_inputs():

    review = load_csv(REVIEW_FILE)
    decisions = load_csv(DECISION_FILE)
    candidates = load_csv(CANDIDATE_FILE)
    silver = load_csv(SILVER_FILE)
    bronze = load_csv(BRONZE_FILE)
    master = load_csv(MASTER_FILE)
    crosswalk = load_csv(CROSSWALK_FILE)

    validate_column_groups = [
        (
            review,
            {
                "review_id",
                "candidate_id",
                "review_reason",
                "review_status",
            },
            "Review queue"
        ),
        (
            decisions,
            {
                "candidate_id",
                "matching_decision",
                "decision_reason",
            },
            "Matching decisions"
        ),
        (
            candidates,
            {
                "candidate_id",
                "standardized_item_id_a",
                "standardized_item_id_b",
            },
            "Candidates"
        ),
        (
            silver,
            {
                "standardized_item_id",
                "source_record_id",
                "normalized_description",
                "normalized_category",
            },
            "Silver"
        ),
        (
            bronze,
            {
                "source_record_id",
                "raw_description",
                "source_system",
                "source_item_id",
            },
            "Bronze"
        ),
        (
            master,
            {
                "common_item_id",
                "canonical_description",
                "master_status",
            },
            "Common Item Master"
        ),
        (
            crosswalk,
            {
                "source_record_id",
                "common_item_id",
                "mapping_status",
            },
            "Crosswalk"
        ),
    ]

    for df, required, label in validate_column_groups:
        validate_columns(df, required, label)

    return {
        "review": review,
        "decisions": decisions,
        "candidates": candidates,
        "silver": silver,
        "bronze": bronze,
        "master": master,
        "crosswalk": crosswalk,
    }


# =========================================================
# 3. PREPARE REVIEW INFORMATION
# =========================================================

def create_review_template(data):

    review = data["review"].copy()
    decisions = data["decisions"].copy()
    candidates = data["candidates"].copy()
    silver = data["silver"].copy()
    bronze = data["bronze"].copy()
    master = data["master"].copy()
    crosswalk = data["crosswalk"].copy()

    # Only open review cases are included.
    review = review[
        review["review_status"].astype(str).str.upper() == "OPEN"
    ].copy()

    if review["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate candidate IDs in review queue."
        )

    # Attach candidate item identifiers.
    review = review.merge(
        candidates[
            [
                "candidate_id",
                "standardized_item_id_a",
                "standardized_item_id_b",
            ]
        ],
        on="candidate_id",
        how="left",
        validate="one_to_one"
    )

    # Attach automated decision and explanation.
    review = review.merge(
        decisions[
            [
                "candidate_id",
                "matching_decision",
                "decision_reason",
            ]
        ],
        on="candidate_id",
        how="left",
        validate="one_to_one"
    )

    # Attach source record information.
    silver_columns = [
        "standardized_item_id",
        "source_record_id",
        "normalized_description",
        "normalized_category",
    ]

    silver_a = silver[silver_columns].rename(
        columns={
            "standardized_item_id": "standardized_item_id_a",
            "source_record_id": "source_record_id_a",
            "normalized_description": "normalized_description_a",
            "normalized_category": "category_a",
        }
    )

    silver_b = silver[silver_columns].rename(
        columns={
            "standardized_item_id": "standardized_item_id_b",
            "source_record_id": "source_record_id_b",
            "normalized_description": "normalized_description_b",
            "normalized_category": "category_b",
        }
    )

    review = review.merge(
        silver_a,
        on="standardized_item_id_a",
        how="left",
        validate="many_to_one"
    )

    review = review.merge(
        silver_b,
        on="standardized_item_id_b",
        how="left",
        validate="many_to_one"
    )

    # Attach original source descriptions.
    bronze_columns = [
        "source_record_id",
        "raw_description",
        "source_system",
        "source_item_id",
    ]

    bronze_a = bronze[bronze_columns].rename(
        columns={
            "source_record_id": "source_record_id_a",
            "raw_description": "raw_description_a",
            "source_system": "source_system_a",
            "source_item_id": "source_item_id_a",
        }
    )

    bronze_b = bronze[bronze_columns].rename(
        columns={
            "source_record_id": "source_record_id_b",
            "raw_description": "raw_description_b",
            "source_system": "source_system_b",
            "source_item_id": "source_item_id_b",
        }
    )

    review = review.merge(
        bronze_a,
        on="source_record_id_a",
        how="left",
        validate="many_to_one"
    )

    review = review.merge(
        bronze_b,
        on="source_record_id_b",
        how="left",
        validate="many_to_one"
    )

    # Attach current Common Item IDs.
    crosswalk_lookup = crosswalk[
        crosswalk["is_current"].astype(str).str.lower().isin(
            ["true", "1"]
        )
    ][
        ["source_record_id", "common_item_id", "mapping_status"]
    ]

    review = review.merge(
        crosswalk_lookup.rename(
            columns={
                "source_record_id": "source_record_id_a",
                "common_item_id": "current_common_item_id_a",
                "mapping_status": "mapping_status_a",
            }
        ),
        on="source_record_id_a",
        how="left",
        validate="many_to_one"
    )

    review = review.merge(
        crosswalk_lookup.rename(
            columns={
                "source_record_id": "source_record_id_b",
                "common_item_id": "current_common_item_id_b",
                "mapping_status": "mapping_status_b",
            }
        ),
        on="source_record_id_b",
        how="left",
        validate="many_to_one"
    )

    # Attach current canonical descriptions.
    master_lookup = master[
        ["common_item_id", "canonical_description"]
    ]

    review = review.merge(
        master_lookup.rename(
            columns={
                "common_item_id": "current_common_item_id_a",
                "canonical_description": "canonical_description_a",
            }
        ),
        on="current_common_item_id_a",
        how="left",
        validate="many_to_one"
    )

    review = review.merge(
        master_lookup.rename(
            columns={
                "common_item_id": "current_common_item_id_b",
                "canonical_description": "canonical_description_b",
            }
        ),
        on="current_common_item_id_b",
        how="left",
        validate="many_to_one"
    )

    # Validate that all review cases have the required information.
    required_review_fields = [
        "source_record_id_a",
        "source_record_id_b",
        "current_common_item_id_a",
        "current_common_item_id_b",
        "raw_description_a",
        "raw_description_b",
    ]

    if review[required_review_fields].isna().any().any():
        raise ValueError(
            "One or more review cases have missing source or master "
            "references. Resolve these before creating the template."
        )

    # Create reviewer input columns.
    review["review_decision"] = ""
    review["reviewer_id"] = ""
    review["review_comments"] = ""
    review["relationship_reason"] = ""

    output_columns = [
        "review_id",
        "candidate_id",

        "standardized_item_id_a",
        "standardized_item_id_b",

        "source_record_id_a",
        "source_record_id_b",

        "source_system_a",
        "source_system_b",

        "source_item_id_a",
        "source_item_id_b",

        "raw_description_a",
        "raw_description_b",

        "normalized_description_a",
        "normalized_description_b",

        "category_a",
        "category_b",

        "current_common_item_id_a",
        "current_common_item_id_b",

        "canonical_description_a",
        "canonical_description_b",

        "mapping_status_a",
        "mapping_status_b",

        "matching_decision",
        "decision_reason",

        "review_decision",
        "reviewer_id",
        "review_comments",
        "relationship_reason",
    ]

    return review[output_columns]


# =========================================================
# 4. MAIN EXECUTION
# =========================================================

def main():

    print("Loading project data...")

    data = load_inputs()

    print(
        f"Open review cases: "
        f"{len(data['review'][data['review']['review_status'] == 'OPEN'])}"
    )

    print("\nPreparing reviewer decision template...")

    template = create_review_template(data)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "It has not been overwritten to protect reviewer input."
        )

    template.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("REVIEW TEMPLATE SUMMARY")
    print("=" * 55)

    print(f"Review cases: {len(template)}")
    print(f"Template columns: {len(template.columns)}")

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\nReview template created successfully.")


if __name__ == "__main__":
    main()
