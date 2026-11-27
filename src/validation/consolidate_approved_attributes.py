
from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
BACKUP_DIR = DATA_DIR / "backups"

MASTER_FILE = DATA_DIR / "item_common_master.csv"
CROSSWALK_FILE = DATA_DIR / "item_crosswalk.csv"
REVIEW_FILE = DATA_DIR / "review_decision_template.csv"

ATTRIBUTE_AUDIT_FILE = DATA_DIR / "item_master_attribute_audit.csv"
ATTRIBUTE_CONFLICT_FILE = DATA_DIR / "item_master_attribute_conflicts.csv"

RULE_VERSION = "attribute_consolidation_v1.0"

ATTRIBUTE_AUDIT_COLUMNS = [
    "attribute_audit_id",
    "review_id",
    "source_common_item_id",
    "target_common_item_id",
    "source_record_id",
    "attribute_name",
    "previous_value",
    "new_value",
    "change_type",
    "change_reason",
    "changed_by",
    "changed_at",
    "rule_version",
]

CONFLICT_COLUMNS = [
    "conflict_id",
    "review_id",
    "source_common_item_id",
    "target_common_item_id",
    "source_record_id",
    "attribute_name",
    "source_value",
    "target_value",
    "conflict_status",
    "review_reason",
    "detected_at",
]

REQUIRED_REVIEW_COLUMNS = [
    "review_id",
    "source_record_id_a",
    "source_record_id_b",
    "current_common_item_id_a",
    "current_common_item_id_b",
    "review_decision",
    "reviewer_id",
    "review_comments",
]

REQUIRED_MASTER_COLUMNS = [
    "common_item_id",
    "critical_attributes",
    "master_status",
    "updated_at",
    "merged_into_common_item_id",
]

REQUIRED_CROSSWALK_COLUMNS = [
    "source_record_id",
    "common_item_id",
    "mapping_status",
    "is_current",
]


# ============================================================
# UTILITIES
# ============================================================

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def is_missing_attribute(value) -> bool:
    if value is None:
        return True

    text = str(value).strip()

    return text.upper() in {
        "",
        "NAN",
        "NONE",
        "NULL",
        "NOT_STATED",
        "UNKNOWN",
        "N/A",
        "NOT APPLICABLE",
    }


def normalized_for_comparison(value) -> str:
    return str(value).strip().casefold()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8-sig",
    )


def read_optional_csv(
    path: Path,
    columns: list[str],
) -> pd.DataFrame:

    if not path.exists():
        return pd.DataFrame(columns=columns)

    df = read_csv(path)

    for column in columns:
        if column not in df.columns:
            df[column] = ""

    return df


def validate_columns(
    df: pd.DataFrame,
    required: list[str],
    filename: str,
) -> None:

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )


def parse_attributes(value, common_item_id: str) -> dict:
    if pd.isna(value) or not str(value).strip():
        return {}

    try:
        attributes = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid critical_attributes JSON for "
            f"{common_item_id}: {exc}"
        ) from exc

    if not isinstance(attributes, dict):
        raise ValueError(
            f"critical_attributes must be a JSON object "
            f"for {common_item_id}."
        )

    return attributes


def write_csv_atomic(
    df: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            prefix=f"{path.stem}_",
            dir=path.parent,
            delete=False,
            encoding="utf-8-sig",
            newline="",
        ) as temp_file:

            temp_path = Path(temp_file.name)
            df.to_csv(temp_file, index=False)

        os.replace(temp_path, path)

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def backup_files(paths: list[Path]) -> None:

    existing = [path for path in paths if path.exists()]

    if not existing:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_folder = BACKUP_DIR / timestamp
    backup_folder.mkdir(parents=True, exist_ok=True)

    for path in existing:
        shutil.copy2(
            path,
            backup_folder / path.name,
        )

    print(f"Backup created: {backup_folder}")


# ============================================================
# RECORD LOOKUPS
# ============================================================

def get_master_index(
    master: pd.DataFrame,
    common_item_id: str,
) -> int:

    matches = master.index[
        master["common_item_id"].astype(str).str.strip()
        == common_item_id
    ].tolist()

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one master record for "
            f"{common_item_id}; found {len(matches)}."
        )

    return matches[0]


def get_current_mapping(
    crosswalk: pd.DataFrame,
    source_record_id: str,
) -> pd.Series:

    rows = crosswalk[
        crosswalk["source_record_id"].astype(str).str.strip()
        == source_record_id
    ]

    current = rows[
        rows["is_current"].apply(parse_bool)
    ]

    if len(current) != 1:
        raise ValueError(
            f"Expected one current mapping for "
            f"{source_record_id}; found {len(current)}."
        )

    return current.iloc[0]


# ============================================================
# ATTRIBUTE CONSOLIDATION
# ============================================================

def consolidate_attributes(
    master: pd.DataFrame,
    source_index: int,
    target_index: int,
    review: pd.Series,
    attribute_audit: pd.DataFrame,
    conflicts: pd.DataFrame,
    timestamp: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, int]:

    source_common_id = clean_text(
        master.loc[source_index, "common_item_id"]
    )

    target_common_id = clean_text(
        master.loc[target_index, "common_item_id"]
    )

    review_id = clean_text(review["review_id"])
    source_record_id = clean_text(
        review["source_record_id_b"]
    )

    reviewer_id = clean_text(review["reviewer_id"])
    comments = clean_text(review["review_comments"])

    source_attributes = parse_attributes(
        master.loc[source_index, "critical_attributes"],
        source_common_id,
    )

    target_attributes = parse_attributes(
        master.loc[target_index, "critical_attributes"],
        target_common_id,
    )

    copied_count = 0
    conflict_count = 0

    for attribute_name, source_value in source_attributes.items():

        # Do not copy missing or unreliable values.
        if is_missing_attribute(source_value):
            continue

        target_value = target_attributes.get(attribute_name)

        # Case 1: The target does not have this attribute.
        if is_missing_attribute(target_value):

            target_attributes[attribute_name] = source_value
            copied_count += 1

            audit_row = {
                "attribute_audit_id": new_id(),
                "review_id": review_id,
                "source_common_item_id": source_common_id,
                "target_common_item_id": target_common_id,
                "source_record_id": source_record_id,
                "attribute_name": attribute_name,
                "previous_value": "",
                "new_value": str(source_value),
                "change_type": "APPROVED_ATTRIBUTE_ENRICHMENT",
                "change_reason": comments,
                "changed_by": reviewer_id,
                "changed_at": timestamp,
                "rule_version": RULE_VERSION,
            }

            attribute_audit = pd.concat(
                [
                    attribute_audit,
                    pd.DataFrame([audit_row]),
                ],
                ignore_index=True,
            )

        # Case 2: The target already has the same value.
        elif (
            normalized_for_comparison(target_value)
            == normalized_for_comparison(source_value)
        ):
            continue

        # Case 3: Both records have values, but they disagree.
        else:

            conflict_key_exists = (
                (conflicts["review_id"].astype(str) == review_id)
                & (
                    conflicts["attribute_name"].astype(str)
                    == attribute_name
                )
            ).any()

            if not conflict_key_exists:

                conflict_row = {
                    "conflict_id": new_id(),
                    "review_id": review_id,
                    "source_common_item_id": source_common_id,
                    "target_common_item_id": target_common_id,
                    "source_record_id": source_record_id,
                    "attribute_name": attribute_name,
                    "source_value": str(source_value),
                    "target_value": str(target_value),
                    "conflict_status": "OPEN",
                    "review_reason": (
                        "Approved merge contains conflicting "
                        "canonical attribute values."
                    ),
                    "detected_at": timestamp,
                }

                conflicts = pd.concat(
                    [
                        conflicts,
                        pd.DataFrame([conflict_row]),
                    ],
                    ignore_index=True,
                )

            conflict_count += 1

    # Persist updated canonical attributes.
    master.loc[
        target_index,
        "critical_attributes",
    ] = json.dumps(
        target_attributes,
        ensure_ascii=False,
        sort_keys=True,
    )

    return (
        master,
        attribute_audit,
        conflicts,
        copied_count,
        conflict_count,
    )


# ============================================================
# MAIN PROCESS
# ============================================================

def main() -> None:

    print("=" * 70)
    print("APPROVED COMMON ITEM ATTRIBUTE CONSOLIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    master = read_csv(MASTER_FILE)
    crosswalk = read_csv(CROSSWALK_FILE)
    reviews = read_csv(REVIEW_FILE)

    attribute_audit = read_optional_csv(
        ATTRIBUTE_AUDIT_FILE,
        ATTRIBUTE_AUDIT_COLUMNS,
    )

    conflicts = read_optional_csv(
        ATTRIBUTE_CONFLICT_FILE,
        CONFLICT_COLUMNS,
    )

    # --------------------------------------------------------
    # Validate schemas
    # --------------------------------------------------------

    validate_columns(
        master,
        REQUIRED_MASTER_COLUMNS,
        "Common Item master",
    )

    validate_columns(
        crosswalk,
        REQUIRED_CROSSWALK_COLUMNS,
        "Crosswalk",
    )

    validate_columns(
        reviews,
        REQUIRED_REVIEW_COLUMNS,
        "Review template",
    )

    if reviews["review_id"].duplicated().any():
        raise ValueError(
            "Duplicate review IDs found in review template."
        )

    # --------------------------------------------------------
    # Work in memory before writing
    # --------------------------------------------------------

    timestamp = now_utc()

    approved_reviews = reviews[
        reviews["review_decision"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        == "APPROVE_MATCH"
    ]

    copied_total = 0
    conflict_total = 0
    processed_total = 0

    print(
        f"\nApproved review cases: {len(approved_reviews)}"
    )

    for _, review in approved_reviews.iterrows():

        review_id = clean_text(review["review_id"])

        source_record_a = clean_text(
            review["source_record_id_a"]
        )

        source_record_b = clean_text(
            review["source_record_id_b"]
        )

        common_a = clean_text(
            review["current_common_item_id_a"]
        )

        common_b = clean_text(
            review["current_common_item_id_b"]
        )

        print("\n" + "-" * 60)
        print(f"Review ID: {review_id}")
        print(f"Canonical Common Item: {common_a}")
        print(f"Merged Common Item: {common_b}")

        if not all([
            source_record_a,
            source_record_b,
            common_a,
            common_b,
        ]):
            raise ValueError(
                f"Missing source or Common Item ID in review {review_id}."
            )

        if common_a == common_b:
            raise ValueError(
                f"Expected two different Common Item IDs in "
                f"review {review_id}."
            )

        # Confirm both source records currently map to A.
        mapping_a = get_current_mapping(
            crosswalk,
            source_record_a,
        )

        mapping_b = get_current_mapping(
            crosswalk,
            source_record_b,
        )

        for mapping, source_record_id in [
            (mapping_a, source_record_a),
            (mapping_b, source_record_b),
        ]:

            if clean_text(mapping["common_item_id"]) != common_a:
                raise ValueError(
                    f"Current mapping for {source_record_id} "
                    f"does not point to {common_a}."
                )

            if clean_text(mapping["mapping_status"]).upper() != "APPROVED":
                raise ValueError(
                    f"Mapping for {source_record_id} is not APPROVED."
                )

        source_index = get_master_index(master, common_b)
        target_index = get_master_index(master, common_a)

        # Confirm that B is a merged record pointing to A.
        source_status = clean_text(
            master.loc[source_index, "master_status"]
        ).upper()

        merged_into = clean_text(
            master.loc[source_index, "merged_into_common_item_id"]
        )

        if source_status != "MERGED" or merged_into != common_a:
            raise ValueError(
                f"{common_b} is not correctly marked as merged into "
                f"{common_a}."
            )

        # ----------------------------------------------------
        # Consolidate attributes
        # ----------------------------------------------------

        (
            master,
            attribute_audit,
            conflicts,
            copied_count,
            conflict_count,
        ) = consolidate_attributes(
            master=master,
            source_index=source_index,
            target_index=target_index,
            review=review,
            attribute_audit=attribute_audit,
            conflicts=conflicts,
            timestamp=timestamp,
        )

        # The retained Common Item is now human-approved.
        master.loc[
            target_index,
            "master_status",
        ] = "APPROVED"

        master.loc[
            target_index,
            "updated_at",
        ] = timestamp

        copied_total += copied_count
        conflict_total += conflict_count
        processed_total += 1

        print(f"Attributes copied: {copied_count}")
        print(f"Attribute conflicts: {conflict_count}")

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    current_rows = crosswalk[
        crosswalk["is_current"].apply(parse_bool)
    ]

    current_counts = current_rows.groupby(
        "source_record_id"
    ).size()

    invalid_current = current_counts[
        current_counts != 1
    ]

    if not invalid_current.empty:
        raise ValueError(
            "Crosswalk current-mapping validation failed: "
            f"{invalid_current.to_dict()}"
        )

    print("\n" + "=" * 70)
    print("POST-CONSOLIDATION VALIDATION")
    print("=" * 70)

    for _, review in approved_reviews.iterrows():

        common_a = clean_text(
            review["current_common_item_id_a"]
        )

        common_b = clean_text(
            review["current_common_item_id_b"]
        )

        target_index = get_master_index(master, common_a)
        source_index = get_master_index(master, common_b)

        target_attributes = parse_attributes(
            master.loc[target_index, "critical_attributes"],
            common_a,
        )

        source_attributes = parse_attributes(
            master.loc[source_index, "critical_attributes"],
            common_b,
        )

        missing_after_merge = []

        for attribute_name, source_value in source_attributes.items():

            if is_missing_attribute(source_value):
                continue

            target_value = target_attributes.get(attribute_name)

            if is_missing_attribute(target_value):
                missing_after_merge.append(attribute_name)

        print(f"\n{common_a}:")
        print(
            "Canonical attributes:",
            json.dumps(
                target_attributes,
                ensure_ascii=False,
                sort_keys=True,
            ),
        )

        if missing_after_merge:
            print(
                "Attributes still missing from canonical master:",
                missing_after_merge,
            )

        else:
            print(
                "All non-missing source attributes are represented "
                "in the canonical master."
            )

    # --------------------------------------------------------
    # Backup and write
    # --------------------------------------------------------

    output_files = [
        MASTER_FILE,
        ATTRIBUTE_AUDIT_FILE,
        ATTRIBUTE_CONFLICT_FILE,
    ]

    backup_files(output_files)

    write_csv_atomic(master, MASTER_FILE)

    write_csv_atomic(
        attribute_audit,
        ATTRIBUTE_AUDIT_FILE,
    )

    write_csv_atomic(
        conflicts,
        ATTRIBUTE_CONFLICT_FILE,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ATTRIBUTE CONSOLIDATION COMPLETED")
    print("=" * 70)

    print(f"Approved reviews processed: {processed_total}")
    print(f"Attributes copied: {copied_total}")
    print(f"Attribute conflicts detected: {conflict_total}")
    print(f"Attribute audit records: {len(attribute_audit)}")
    print(f"Open attribute conflicts: {(conflicts['conflict_status'] == 'OPEN').sum()}")

    print("\nUpdated files:")
    print("- item_common_master.csv")
    print("- item_master_attribute_audit.csv")
    print("- item_master_attribute_conflicts.csv")

    print("\nProcessing completed successfully.")


if __name__ == "__main__":
    main()
