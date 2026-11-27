
from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BACKUP_DIR = PROCESSED_DIR / "backups"

REVIEW_FILE = PROCESSED_DIR / "review_decision_template.csv"
MASTER_FILE = PROCESSED_DIR / "item_common_master.csv"
CROSSWALK_FILE = PROCESSED_DIR / "item_crosswalk.csv"
REVIEW_QUEUE_FILE = PROCESSED_DIR / "item_review_queue.csv"
RELATIONSHIP_FILE = PROCESSED_DIR / "item_relationship.csv"
AUDIT_FILE = PROCESSED_DIR / "item_mapping_audit.csv"

RULE_VERSION = "human_review_v1.0"

ALLOWED_DECISIONS = {
    "APPROVE_MATCH",
    "REQUEST_INFORMATION",
    "REJECT_MATCH",
    "LINK_ALTERNATE",
}

MASTER_COLUMNS = [
    "common_item_id",
    "canonical_description",
    "item_type",
    "category_id",
    "family_id",
    "manufacturer",
    "mpn",
    "canonical_uom",
    "critical_attributes",
    "master_status",
    "created_at",
    "updated_at",
]

CROSSWALK_COLUMNS = [
    "crosswalk_id",
    "source_record_id",
    "common_item_id",
    "mapping_status",
    "mapping_method",
    "mapping_confidence",
    "valid_from",
    "valid_to",
    "is_current",
    "approved_by",
    "approved_at",
    "created_at",
]

REVIEW_QUEUE_COLUMNS = [
    "review_id",
    "source_record_id",
    "candidate_id",
    "review_reason",
    "review_priority",
    "assigned_to",
    "review_status",
    "review_decision",
    "review_comments",
    "reviewed_at",
    "created_at",
]

RELATIONSHIP_COLUMNS = [
    "relationship_id",
    "source_common_item_id",
    "target_common_item_id",
    "relationship_type",
    "approval_status",
    "relationship_reason",
    "evidence_reference",
    "valid_from",
    "valid_to",
    "created_at",
]

AUDIT_COLUMNS = [
    "audit_id",
    "crosswalk_id",
    "source_record_id",
    "previous_common_item_id",
    "new_common_item_id",
    "previous_status",
    "new_status",
    "change_type",
    "change_reason",
    "changed_by",
    "changed_at",
    "rule_version",
]

REVIEW_TEMPLATE_REQUIRED = [
    "review_id",
    "candidate_id",
    "source_record_id_a",
    "source_record_id_b",
    "current_common_item_id_a",
    "current_common_item_id_b",
    "matching_decision",
    "review_decision",
    "reviewer_id",
    "review_comments",
    "relationship_reason",
]


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def parse_bool(value) -> bool:
    """Safely parse booleans read from CSV files."""
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    return pd.read_csv(path, dtype=str, encoding="utf-8-sig")


def read_csv_optional(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)

    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")

    for column in columns:
        if column not in df.columns:
            df[column] = ""

    return df


def validate_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    file_description: str,
) -> None:
    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{file_description} is missing columns: {missing}"
        )


def ensure_columns(
    df: pd.DataFrame,
    required_columns: list[str],
) -> pd.DataFrame:
    for column in required_columns:
        if column not in df.columns:
            df[column] = ""

    return df


def backup_existing_files(paths: list[Path]) -> None:
    existing = [path for path in paths if path.exists()]

    if not existing:
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_folder = BACKUP_DIR / timestamp
    backup_folder.mkdir(parents=True, exist_ok=True)

    for path in existing:
        shutil.copy2(path, backup_folder / path.name)

    print(f"Backup created: {backup_folder}")


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file, then replace the destination."""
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


# ---------------------------------------------------------------------
# Crosswalk utilities
# ---------------------------------------------------------------------

def get_current_mapping(
    crosswalk: pd.DataFrame,
    source_record_id: str,
) -> pd.Series:
    source_rows = crosswalk[
        crosswalk["source_record_id"].astype(str).str.strip()
        == source_record_id
    ].copy()

    current_rows = source_rows[
        source_rows["is_current"].apply(parse_bool)
    ]

    if len(current_rows) != 1:
        raise ValueError(
            f"Expected exactly one current crosswalk mapping for "
            f"{source_record_id}; found {len(current_rows)}."
        )

    return current_rows.iloc[0]


def append_approved_mapping(
    crosswalk: pd.DataFrame,
    source_record_id: str,
    target_common_item_id: str,
    reviewer_id: str,
    timestamp: str,
) -> tuple[pd.DataFrame, str, str, str]:
    """
    Close the previous current mapping and append a new approved mapping.

    Returns:
        updated crosswalk,
        new crosswalk ID,
        previous Common Item ID,
        previous mapping status
    """

    previous = get_current_mapping(
        crosswalk,
        source_record_id,
    )

    previous_common_item_id = clean_text(
        previous["common_item_id"]
    )
    previous_status = clean_text(
        previous["mapping_status"]
    )

    current_mask = (
        (crosswalk["source_record_id"].astype(str).str.strip()
         == source_record_id)
        & crosswalk["is_current"].apply(parse_bool)
    )

    crosswalk.loc[current_mask, "valid_to"] = timestamp
    crosswalk.loc[current_mask, "is_current"] = "False"

    new_crosswalk_id = new_id()

    new_row = {
        "crosswalk_id": new_crosswalk_id,
        "source_record_id": source_record_id,
        "common_item_id": target_common_item_id,
        "mapping_status": "APPROVED",
        "mapping_method": "HUMAN_REVIEW_APPROVAL",
        "mapping_confidence": "1.0",
        "valid_from": timestamp,
        "valid_to": "",
        "is_current": "True",
        "approved_by": reviewer_id,
        "approved_at": timestamp,
        "created_at": timestamp,
    }

    crosswalk = pd.concat(
        [crosswalk, pd.DataFrame([new_row])],
        ignore_index=True,
    )

    return (
        crosswalk,
        new_crosswalk_id,
        previous_common_item_id,
        previous_status,
    )


# ---------------------------------------------------------------------
# Master and relationship utilities
# ---------------------------------------------------------------------

def get_master_row(
    master: pd.DataFrame,
    common_item_id: str,
) -> pd.Series:
    rows = master[
        master["common_item_id"].astype(str).str.strip()
        == common_item_id
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected one master record for {common_item_id}; "
            f"found {len(rows)}."
        )

    return rows.iloc[0]


def add_relationship_if_missing(
    relationships: pd.DataFrame,
    source_common_item_id: str,
    target_common_item_id: str,
    relationship_type: str,
    approval_status: str,
    reason: str,
    timestamp: str,
) -> pd.DataFrame:
    existing = relationships[
        (relationships["source_common_item_id"].astype(str)
         == source_common_item_id)
        & (relationships["target_common_item_id"].astype(str)
           == target_common_item_id)
        & (relationships["relationship_type"].astype(str)
           == relationship_type)
    ]

    if not existing.empty:
        return relationships

    row = {
        "relationship_id": new_id(),
        "source_common_item_id": source_common_item_id,
        "target_common_item_id": target_common_item_id,
        "relationship_type": relationship_type,
        "approval_status": approval_status,
        "relationship_reason": reason,
        "evidence_reference": "",
        "valid_from": timestamp,
        "valid_to": "",
        "created_at": timestamp,
    }

    return pd.concat(
        [relationships, pd.DataFrame([row])],
        ignore_index=True,
    )


# ---------------------------------------------------------------------
# Review queue utilities
# ---------------------------------------------------------------------

def update_review_queue(
    review_queue: pd.DataFrame,
    review: pd.Series,
    decision: str,
    reviewer_id: str,
    comments: str,
    timestamp: str,
) -> pd.DataFrame:

    review_id = clean_text(review["review_id"])
    candidate_id = clean_text(review["candidate_id"])

    matching = (
        review_queue["review_id"].astype(str).str.strip()
        == review_id
    )

    if "candidate_id" in review_queue.columns:
        matching &= (
            review_queue["candidate_id"].astype(str).str.strip()
            == candidate_id
        )

    positions = review_queue.index[matching].tolist()

    if len(positions) > 1:
        raise ValueError(
            f"Multiple review queue records found for review "
            f"{review_id} and candidate {candidate_id}."
        )

    if not positions:
        new_row = {column: "" for column in review_queue.columns}
        new_row["review_id"] = review_id
        new_row["candidate_id"] = candidate_id
        new_row["source_record_id"] = clean_text(
            review["source_record_id_a"]
        )
        new_row["created_at"] = timestamp

        review_queue = pd.concat(
            [review_queue, pd.DataFrame([new_row])],
            ignore_index=True,
        )

        position = review_queue.index[-1]
    else:
        position = positions[0]

    if decision == "REQUEST_INFORMATION":
        status = "PENDING_INFORMATION"
    else:
        status = "RESOLVED"

    review_queue.loc[position, "review_status"] = status
    review_queue.loc[position, "review_decision"] = decision
    review_queue.loc[position, "review_comments"] = comments
    review_queue.loc[position, "assigned_to"] = reviewer_id
    review_queue.loc[position, "reviewed_at"] = timestamp

    return review_queue


# ---------------------------------------------------------------------
# Audit utility
# ---------------------------------------------------------------------

def append_audit_record(
    audit: pd.DataFrame,
    crosswalk_id: str,
    source_record_id: str,
    previous_common_item_id: str,
    new_common_item_id: str,
    previous_status: str,
    new_status: str,
    change_type: str,
    reason: str,
    reviewer_id: str,
    timestamp: str,
) -> pd.DataFrame:

    row = {
        "audit_id": new_id(),
        "crosswalk_id": crosswalk_id,
        "source_record_id": source_record_id,
        "previous_common_item_id": previous_common_item_id,
        "new_common_item_id": new_common_item_id,
        "previous_status": previous_status,
        "new_status": new_status,
        "change_type": change_type,
        "change_reason": reason,
        "changed_by": reviewer_id,
        "changed_at": timestamp,
        "rule_version": RULE_VERSION,
    }

    return pd.concat(
        [audit, pd.DataFrame([row])],
        ignore_index=True,
    )


# ---------------------------------------------------------------------
# Decision processing
# ---------------------------------------------------------------------

def process_approve_match(
    review: pd.Series,
    master: pd.DataFrame,
    crosswalk: pd.DataFrame,
    relationships: pd.DataFrame,
    audit: pd.DataFrame,
    timestamp: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:

    source_a = clean_text(review["source_record_id_a"])
    source_b = clean_text(review["source_record_id_b"])

    common_a = clean_text(review["current_common_item_id_a"])
    common_b = clean_text(review["current_common_item_id_b"])

    reviewer_id = clean_text(review["reviewer_id"])
    comments = clean_text(review["review_comments"])
    reason = clean_text(review["decision_reason"])

    if not all([source_a, source_b, common_a, common_b]):
        raise ValueError("Approval row contains missing source or Common Item IDs.")

    if source_a == source_b or common_a == common_b:
        raise ValueError(
            "APPROVE_MATCH requires two different source records "
            "and two different provisional Common Item IDs."
        )

    # Idempotency check: both sources already point to A as approved.
    current_a = get_current_mapping(crosswalk, source_a)
    current_b = get_current_mapping(crosswalk, source_b)

    current_a_id = clean_text(current_a["common_item_id"])
    current_b_id = clean_text(current_b["common_item_id"])

    status_a = clean_text(current_a["mapping_status"])
    status_b = clean_text(current_b["mapping_status"])

    master_b = get_master_row(master, common_b)
    master_b_status = clean_text(master_b["master_status"]).upper()

    if (
        current_a_id == common_a
        and current_b_id == common_a
        and status_a == "APPROVED"
        and status_b == "APPROVED"
        and master_b_status == "MERGED"
    ):
        return (
            master,
            crosswalk,
            relationships,
            audit,
            "ALREADY_APPLIED",
        )

    # Protect against stale review templates or changed mappings.
    if current_a_id != common_a or current_b_id != common_b:
        raise ValueError(
            f"Stale approval for review {clean_text(review['review_id'])}. "
            f"Expected current mappings {common_a}/{common_b}, "
            f"but found {current_a_id}/{current_b_id}."
        )

    if status_a.upper() == "MERGED" or status_b.upper() == "MERGED":
        raise ValueError("A source is mapped to a superseded Common Item.")

    # Confirm both master records exist and are eligible.
    master_a = get_master_row(master, common_a)

    if clean_text(master_a["master_status"]).upper() == "MERGED":
        raise ValueError(f"Canonical target {common_a} is already merged.")

    if master_b_status == "MERGED":
        raise ValueError(f"Source Common Item {common_b} is already merged.")

    # Both source records are remapped to the canonical A ID.
    for source_record_id in [source_a, source_b]:
        (
            crosswalk,
            new_crosswalk_id,
            previous_common_id,
            previous_status,
        ) = append_approved_mapping(
            crosswalk=crosswalk,
            source_record_id=source_record_id,
            target_common_item_id=common_a,
            reviewer_id=reviewer_id,
            timestamp=timestamp,
        )

        audit = append_audit_record(
            audit=audit,
            crosswalk_id=new_crosswalk_id,
            source_record_id=source_record_id,
            previous_common_item_id=previous_common_id,
            new_common_item_id=common_a,
            previous_status=previous_status,
            new_status="APPROVED",
            change_type="HUMAN_APPROVED_MERGE",
            reason=comments or reason,
            reviewer_id=reviewer_id,
            timestamp=timestamp,
        )

    # Retain the superseded master record; never delete it.
    master_mask = (
        master["common_item_id"].astype(str).str.strip()
        == common_b
    )

    master.loc[master_mask, "master_status"] = "MERGED"
    master.loc[master_mask, "updated_at"] = timestamp

    # Add explicit lineage showing which Common Item was retained.
    master = ensure_columns(
        master,
        ["merged_into_common_item_id", "merged_at"],
    )

    master.loc[
        master_mask, "merged_into_common_item_id"
    ] = common_a

    master.loc[master_mask, "merged_at"] = timestamp

    relationships = add_relationship_if_missing(
        relationships=relationships,
        source_common_item_id=common_b,
        target_common_item_id=common_a,
        relationship_type="MERGED_INTO",
        approval_status="APPROVED",
        reason=comments or reason,
        timestamp=timestamp,
    )

    return (
        master,
        crosswalk,
        relationships,
        audit,
        "APPLIED",
    )


def process_link_alternate(
    review: pd.Series,
    relationships: pd.DataFrame,
    timestamp: str,
) -> tuple[pd.DataFrame, str]:

    common_a = clean_text(review["current_common_item_id_a"])
    common_b = clean_text(review["current_common_item_id_b"])

    reason = clean_text(review["relationship_reason"])
    comments = clean_text(review["review_comments"])

    if not common_a or not common_b or common_a == common_b:
        raise ValueError("LINK_ALTERNATE requires two different Common Item IDs.")

    if not reason:
        raise ValueError(
            "LINK_ALTERNATE requires a relationship_reason."
        )

    relationships = add_relationship_if_missing(
        relationships=relationships,
        source_common_item_id=common_a,
        target_common_item_id=common_b,
        relationship_type="APPROVED_ALTERNATE",
        approval_status="APPROVED",
        reason=reason or comments,
        timestamp=timestamp,
    )

    return relationships, "APPLIED"


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 65)
    print("COMMON ITEM MASTER - HUMAN REVIEW PROCESSOR")
    print("=" * 65)

    # Load input and existing outputs.
    review_df = read_csv_required(REVIEW_FILE)
    master = read_csv_required(MASTER_FILE)
    crosswalk = read_csv_required(CROSSWALK_FILE)

    review_queue = read_csv_optional(
        REVIEW_QUEUE_FILE,
        REVIEW_QUEUE_COLUMNS,
    )
    relationships = read_csv_optional(
        RELATIONSHIP_FILE,
        RELATIONSHIP_COLUMNS,
    )
    audit = read_csv_optional(
        AUDIT_FILE,
        AUDIT_COLUMNS,
    )

    # Validate schemas.
    validate_columns(
        review_df,
        REVIEW_TEMPLATE_REQUIRED,
        "Review decision template",
    )
    validate_columns(
        master,
        MASTER_COLUMNS,
        "Common Item master",
    )
    validate_columns(
        crosswalk,
        CROSSWALK_COLUMNS,
        "Crosswalk",
    )
    validate_columns(
        review_queue,
        REVIEW_QUEUE_COLUMNS,
        "Review queue",
    )

    master = ensure_columns(master, MASTER_COLUMNS)
    crosswalk = ensure_columns(crosswalk, CROSSWALK_COLUMNS)
    review_queue = ensure_columns(review_queue, REVIEW_QUEUE_COLUMNS)
    relationships = ensure_columns(relationships, RELATIONSHIP_COLUMNS)
    audit = ensure_columns(audit, AUDIT_COLUMNS)

    if review_df["review_id"].duplicated().any():
        duplicates = review_df.loc[
            review_df["review_id"].duplicated(keep=False),
            "review_id",
        ].tolist()

        raise ValueError(
            f"Duplicate review IDs found in template: {duplicates}"
        )

    # Validate all submitted decisions before processing.
    decisions = (
        review_df["review_decision"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    missing_decisions = decisions[decisions == ""].index.tolist()

    if missing_decisions:
        raise ValueError(
            f"Review decisions are missing in template rows: "
            f"{[i + 2 for i in missing_decisions]}"
        )

    invalid_decisions = sorted(
        set(decisions) - ALLOWED_DECISIONS
    )

    if invalid_decisions:
        raise ValueError(
            f"Unsupported review decisions: {invalid_decisions}"
        )

    # Validate reviewer identity for every submitted decision.
    missing_reviewers = review_df[
        review_df["reviewer_id"].fillna("").astype(str).str.strip() == ""
    ]

    if not missing_reviewers.empty:
        raise ValueError("One or more review rows have no reviewer_id.")

    # Work on in-memory data first. Files are not changed until processing
    # and validation have completed.
    timestamp = utc_now()

    counts = {
        "APPROVE_MATCH_APPLIED": 0,
        "APPROVE_MATCH_ALREADY_APPLIED": 0,
        "REQUEST_INFORMATION": 0,
        "REJECT_MATCH": 0,
        "LINK_ALTERNATE_APPLIED": 0,
    }

    for index, review in review_df.iterrows():

        decision = decisions.loc[index]
        reviewer_id = clean_text(review["reviewer_id"])
        comments = clean_text(review["review_comments"])

        print(
            f"\nProcessing review: {clean_text(review['review_id'])}"
        )
        print(f"Decision: {decision}")

        if decision == "APPROVE_MATCH":

            (
                master,
                crosswalk,
                relationships,
                audit,
                result,
            ) = process_approve_match(
                review=review,
                master=master,
                crosswalk=crosswalk,
                relationships=relationships,
                audit=audit,
                timestamp=timestamp,
            )

            if result == "APPLIED":
                counts["APPROVE_MATCH_APPLIED"] += 1
                print("Result: Common Items merged and mappings approved.")
            else:
                counts["APPROVE_MATCH_ALREADY_APPLIED"] += 1
                print("Result: Approval was already applied; no duplicate changes.")

        elif decision == "REQUEST_INFORMATION":

            counts["REQUEST_INFORMATION"] += 1
            print("Result: Review remains pending information.")

        elif decision == "REJECT_MATCH":

            counts["REJECT_MATCH"] += 1
            print(
                "Result: Candidate match rejected. Existing Common Item "
                "mappings remain unchanged."
            )

        elif decision == "LINK_ALTERNATE":

            relationships, result = process_link_alternate(
                review=review,
                relationships=relationships,
                timestamp=timestamp,
            )

            if result == "APPLIED":
                counts["LINK_ALTERNATE_APPLIED"] += 1

            print("Result: Separate Common Items linked as approved alternates.")

        # Update the review queue for all decision types.
        review_queue = update_review_queue(
            review_queue=review_queue,
            review=review,
            decision=decision,
            reviewer_id=reviewer_id,
            comments=comments,
            timestamp=timestamp,
        )

    # -----------------------------------------------------------------
    # Final validation before writing
    # -----------------------------------------------------------------

    current_rows = crosswalk[
        crosswalk["is_current"].apply(parse_bool)
    ]

    current_counts = current_rows.groupby(
        "source_record_id"
    ).size()

    duplicate_current = current_counts[current_counts != 1]

    if not duplicate_current.empty:
        raise ValueError(
            "Crosswalk validation failed. Some source records do not "
            "have exactly one current mapping: "
            f"{duplicate_current.to_dict()}"
        )

    # Every approved merge must point both source records to the retained ID.
    for _, review in review_df.iterrows():

        decision = clean_text(review["review_decision"]).upper()

        if decision != "APPROVE_MATCH":
            continue

        source_a = clean_text(review["source_record_id_a"])
        source_b = clean_text(review["source_record_id_b"])
        common_a = clean_text(review["current_common_item_id_a"])
        common_b = clean_text(review["current_common_item_id_b"])

        current_a = get_current_mapping(crosswalk, source_a)
        current_b = get_current_mapping(crosswalk, source_b)

        # If this approval was already applied, the current target is A.
        if (
            clean_text(current_a["common_item_id"]) != common_a
            or clean_text(current_b["common_item_id"]) != common_a
        ):
            raise ValueError(
                f"Post-processing validation failed for review "
                f"{clean_text(review['review_id'])}."
            )

        merged_row = get_master_row(master, common_b)

        if clean_text(merged_row["master_status"]).upper() != "MERGED":
            raise ValueError(
                f"Superseded master {common_b} was not marked MERGED."
            )

    # -----------------------------------------------------------------
    # Backup and write outputs
    # -----------------------------------------------------------------

    output_files = [
        MASTER_FILE,
        CROSSWALK_FILE,
        REVIEW_QUEUE_FILE,
        RELATIONSHIP_FILE,
        AUDIT_FILE,
    ]

    backup_existing_files(output_files)

    write_csv_atomic(master, MASTER_FILE)
    write_csv_atomic(crosswalk, CROSSWALK_FILE)
    write_csv_atomic(review_queue, REVIEW_QUEUE_FILE)
    write_csv_atomic(relationships, RELATIONSHIP_FILE)
    write_csv_atomic(audit, AUDIT_FILE)

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    print("\n" + "=" * 65)
    print("PROCESSING COMPLETED")
    print("=" * 65)

    for name, count in counts.items():
        print(f"{name}: {count}")

    print("\nOutput validation:")
    print(f"Common Item master records: {len(master)}")
    print(f"Crosswalk records (including history): {len(crosswalk)}")
    print(f"Current crosswalk mappings: {len(current_rows)}")
    print(f"Review queue records: {len(review_queue)}")
    print(f"Relationship records: {len(relationships)}")
    print(f"Audit records: {len(audit)}")

    print("\nUpdated files:")
    for path in output_files:
        print(f"- {path.relative_to(PROJECT_ROOT)}")

    print("\nHuman review processing finished successfully.")


if __name__ == "__main__":
    main()
