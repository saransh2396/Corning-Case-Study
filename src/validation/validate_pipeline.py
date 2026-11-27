
from pathlib import Path
import sys
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"

FILES = {
    "bronze": "bronze_item_source.csv",
    "silver": "silver_item_standardized.csv",
    "attributes": "item_attribute_value.csv",
    "candidates": "item_candidate_pairs.csv",
    "decisions": "item_matching_decisions.csv",
    "master": "item_common_master.csv",
    "crosswalk": "item_crosswalk.csv",
    "review": "item_review_queue.csv",
    "relationships": "item_relationship.csv",
    "mapping_audit": "item_mapping_audit.csv",
    "attribute_audit": "item_master_attribute_audit.csv",
    "attribute_conflicts": "item_master_attribute_conflicts.csv",
}

REPORT_PATH = DATA_DIR / "pipeline_validation_report.csv"

results = []


# =========================================================
# COMMON VALIDATION FUNCTIONS
# =========================================================

def load_csv(key):
    path = DATA_DIR / FILES[key]

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return pd.read_csv(path, encoding="utf-8-sig")


def record(check, status, observed, expected, details=""):
    results.append({
        "check_name": check,
        "status": status,
        "observed": str(observed),
        "expected": str(expected),
        "details": details
    })


def check_columns(df, required, name):
    missing = [c for c in required if c not in df.columns]

    record(
        f"{name}: required columns",
        "FAIL" if missing else "PASS",
        missing if missing else "All present",
        required,
        "Missing columns prevent downstream validation."
        if missing else ""
    )

    return len(missing) == 0


def check_unique(df, column, name):
    if column not in df.columns:
        return

    duplicates = int(df[column].duplicated().sum())

    record(
        f"{name}: unique {column}",
        "FAIL" if duplicates else "PASS",
        duplicates,
        0
    )


def normalize_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def set_difference(left, right):
    return set(left.dropna()) - set(right.dropna())


# =========================================================
# LOAD DATASETS
# =========================================================

data = {key: load_csv(key) for key in FILES}

bronze = data["bronze"]
silver = data["silver"]
attributes = data["attributes"]
candidates = data["candidates"]
decisions = data["decisions"]
master = data["master"]
crosswalk = data["crosswalk"]
review = data["review"]
relationships = data["relationships"]
mapping_audit = data["mapping_audit"]
attribute_audit = data["attribute_audit"]
attribute_conflicts = data["attribute_conflicts"]


# =========================================================
# 1. BRONZE AND SILVER INTEGRITY
# =========================================================

bronze_ok = check_columns(
    bronze,
    ["source_record_id", "source_system", "raw_description"],
    "Bronze"
)

silver_ok = check_columns(
    silver,
    [
        "standardized_item_id",
        "source_record_id",
        "normalized_description"
    ],
    "Silver"
)

if bronze_ok:
    check_unique(bronze, "source_record_id", "Bronze")

if silver_ok:
    check_unique(silver, "standardized_item_id", "Silver")

    unknown_sources = set_difference(
        silver["source_record_id"],
        bronze["source_record_id"]
    )

    missing_silver_sources = set_difference(
        bronze["source_record_id"],
        silver["source_record_id"]
    )

    record(
        "Silver source references exist in Bronze",
        "FAIL" if unknown_sources else "PASS",
        len(unknown_sources),
        0,
        str(list(unknown_sources)[:10])
    )

    record(
        "Bronze records represented in Silver",
        "FAIL" if missing_silver_sources else "PASS",
        len(missing_silver_sources),
        0,
        str(list(missing_silver_sources)[:10])
    )

    duplicate_source_rows = int(
        silver["source_record_id"].duplicated().sum()
    )

    record(
        "One current standardized row per source record",
        "FAIL" if duplicate_source_rows else "PASS",
        duplicate_source_rows,
        0
    )


# =========================================================
# 2. ATTRIBUTE INTEGRITY
# =========================================================

attributes_ok = check_columns(
    attributes,
    [
        "attribute_value_id",
        "standardized_item_id",
        "attribute_name",
        "normalized_value",
        "attribute_status"
    ],
    "Attributes"
)

if attributes_ok:
    check_unique(
        attributes,
        "attribute_value_id",
        "Attributes"
    )

    unknown_items = set_difference(
        attributes["standardized_item_id"],
        silver["standardized_item_id"]
    )

    record(
        "Attribute references exist in Silver",
        "FAIL" if unknown_items else "PASS",
        len(unknown_items),
        0,
        str(list(unknown_items)[:10])
    )

    allowed_statuses = {
        "EXTRACTED",
        "NOT_STATED",
        "NOT_APPLICABLE",
        "REVIEW_REQUIRED"
    }

    observed_statuses = set(
        attributes["attribute_status"].dropna().astype(str)
    )

    unexpected_statuses = observed_statuses - allowed_statuses

    record(
        "Attribute statuses use recognized values",
        "WARN" if unexpected_statuses else "PASS",
        sorted(unexpected_statuses),
        sorted(allowed_statuses)
    )

    record(
        "Attribute extraction volume",
        "INFO",
        len(attributes),
        "Observed output count"
    )


# =========================================================
# 3. CANDIDATE GENERATION INTEGRITY
# =========================================================

candidate_a = "standardized_item_id_a"
candidate_b = "standardized_item_id_b"

candidate_ok = check_columns(
    candidates,
    [
        "candidate_id",
        candidate_a,
        candidate_b
    ],
    "Candidates"
)

if candidate_ok:
    check_unique(candidates, "candidate_id", "Candidates")

    self_matches = int(
        (candidates[candidate_a] == candidates[candidate_b]).sum()
    )

    record(
        "Candidate pairs contain no self-matches",
        "FAIL" if self_matches else "PASS",
        self_matches,
        0
    )

    pair_keys = candidates.apply(
        lambda row: tuple(sorted([
            str(row[candidate_a]),
            str(row[candidate_b])
        ])),
        axis=1
    )

    duplicate_pairs = int(pair_keys.duplicated().sum())

    record(
        "Candidate pairs are unique",
        "FAIL" if duplicate_pairs else "PASS",
        duplicate_pairs,
        0
    )

    known_items = set(silver["standardized_item_id"].dropna())

    candidate_items = (
        set(candidates[candidate_a].dropna())
        | set(candidates[candidate_b].dropna())
    )

    unknown_candidate_items = candidate_items - known_items

    record(
        "Candidate references exist in Silver",
        "FAIL" if unknown_candidate_items else "PASS",
        len(unknown_candidate_items),
        0,
        str(list(unknown_candidate_items)[:10])
    )


# =========================================================
# 4. MATCHING DECISION INTEGRITY
# =========================================================

# IMPORTANT:
# The actual output schema uses matching_decision,
# not decision.

decision_ok = check_columns(
    decisions,
    ["candidate_id", "matching_decision"],
    "Matching decisions"
)

if decision_ok:
    check_unique(
        decisions,
        "candidate_id",
        "Matching decisions"
    )

    allowed_decisions = {
        "AUTO_MATCH",
        "MANUAL_REVIEW",
        "REJECT_MATCH"
    }

    observed_decisions = set(
        decisions["matching_decision"].dropna().astype(str)
    )

    unexpected_decisions = observed_decisions - allowed_decisions

    record(
        "Matching decision vocabulary",
        "FAIL" if unexpected_decisions else "PASS",
        sorted(unexpected_decisions),
        sorted(allowed_decisions)
    )

    candidate_ids = set(candidates["candidate_id"].dropna())
    decision_ids = set(decisions["candidate_id"].dropna())

    missing_decisions = candidate_ids - decision_ids
    extra_decisions = decision_ids - candidate_ids

    record(
        "Every candidate has exactly one decision",
        "FAIL" if missing_decisions or extra_decisions else "PASS",
        {
            "missing_decisions": len(missing_decisions),
            "extra_decisions": len(extra_decisions)
        },
        "No missing or extra decision records"
    )

    null_decisions = int(
        decisions["matching_decision"].isna().sum()
    )

    record(
        "No null matching decisions",
        "FAIL" if null_decisions else "PASS",
        null_decisions,
        0
    )


# =========================================================
# 5. COMMON ITEM MASTER
# =========================================================

master_ok = check_columns(
    master,
    ["common_item_id", "master_status"],
    "Common Item Master"
)

if master_ok:
    check_unique(master, "common_item_id", "Common Item Master")

    if "merged_into_common_item_id" in master.columns:
        merged = master[
            master["master_status"].astype(str) == "MERGED"
        ]

        missing_targets = merged[
            merged["merged_into_common_item_id"].isna()
        ]

        record(
            "Merged records have a retained target",
            "FAIL" if len(missing_targets) else "PASS",
            len(missing_targets),
            0
        )

        known_ids = set(master["common_item_id"].dropna())

        invalid_targets = (
            set(merged["merged_into_common_item_id"].dropna())
            - known_ids
        )

        record(
            "Merge targets exist in Common Item Master",
            "FAIL" if invalid_targets else "PASS",
            len(invalid_targets),
            0,
            str(list(invalid_targets)[:10])
        )


# =========================================================
# 6. CROSSWALK INTEGRITY
# =========================================================

crosswalk_ok = check_columns(
    crosswalk,
    [
        "source_record_id",
        "common_item_id",
        "mapping_status",
        "is_current"
    ],
    "Crosswalk"
)

if crosswalk_ok:
    current_mask = normalize_bool(crosswalk["is_current"])
    current = crosswalk[current_mask]

    duplicate_current = int(
        current["source_record_id"].duplicated().sum()
    )

    record(
        "At most one current mapping per source record",
        "FAIL" if duplicate_current else "PASS",
        duplicate_current,
        0
    )

    bronze_sources = set(bronze["source_record_id"].dropna())
    current_sources = set(current["source_record_id"].dropna())

    missing_sources = bronze_sources - current_sources
    extra_sources = current_sources - bronze_sources

    record(
        "Every Bronze source has a current crosswalk row",
        "FAIL" if missing_sources or extra_sources else "PASS",
        {
            "missing": len(missing_sources),
            "extra": len(extra_sources)
        },
        "Exact source-record coverage"
    )

    known_common_ids = set(master["common_item_id"].dropna())

    invalid_targets = (
        set(current["common_item_id"].dropna())
        - known_common_ids
    )

    record(
        "Current crosswalk targets exist in master",
        "FAIL" if invalid_targets else "PASS",
        len(invalid_targets),
        0,
        str(list(invalid_targets)[:10])
    )

    historical_count = len(crosswalk) - len(current)

    record(
        "Historical crosswalk rows retained",
        "INFO",
        historical_count,
        "Historical rows expected after approved merges"
    )


# =========================================================
# 7. REVIEW QUEUE
# =========================================================

review_ok = check_columns(
    review,
    ["review_id", "review_status"],
    "Review queue"
)

if review_ok:
    check_unique(review, "review_id", "Review queue")

    record(
        "Review queue volume",
        "INFO",
        len(review),
        "Observed review-case count"
    )

    record(
        "Review status distribution",
        "INFO",
        review["review_status"].value_counts(
            dropna=False
        ).to_dict(),
        "Review cases should remain traceable"
    )


# =========================================================
# 8. ITEM RELATIONSHIPS
# =========================================================

relationship_ok = check_columns(
    relationships,
    [
        "source_common_item_id",
        "target_common_item_id",
        "relationship_type"
    ],
    "Relationships"
)

if relationship_ok:
    known_ids = set(master["common_item_id"].dropna())

    relationship_ids = (
        set(relationships["source_common_item_id"].dropna())
        | set(relationships["target_common_item_id"].dropna())
    )

    invalid_refs = relationship_ids - known_ids

    record(
        "Relationship references exist in master",
        "FAIL" if invalid_refs else "PASS",
        len(invalid_refs),
        0,
        str(list(invalid_refs)[:10])
    )

    self_relationships = int(
        (
            relationships["source_common_item_id"]
            == relationships["target_common_item_id"]
        ).sum()
    )

    record(
        "No self-referential item relationships",
        "FAIL" if self_relationships else "PASS",
        self_relationships,
        0
    )


# =========================================================
# 9. MAPPING AUDIT
# =========================================================

mapping_audit_ok = check_columns(
    mapping_audit,
    [
        "audit_id",
        "source_record_id",
        "change_type",
        "changed_at"
    ],
    "Mapping audit"
)

if mapping_audit_ok:
    check_unique(mapping_audit, "audit_id", "Mapping audit")

    unknown_sources = set_difference(
        mapping_audit["source_record_id"],
        bronze["source_record_id"]
    )

    record(
        "Mapping audit source references exist",
        "FAIL" if unknown_sources else "PASS",
        len(unknown_sources),
        0
    )


# =========================================================
# 10. ATTRIBUTE AUDIT AND CONFLICTS
# =========================================================

attribute_audit_ok = check_columns(
    attribute_audit,
    [
        "source_common_item_id",
        "target_common_item_id",
        "attribute_name"
    ],
    "Attribute audit"
)

if attribute_audit_ok:
    known_ids = set(master["common_item_id"].dropna())

    audit_ids = (
        set(attribute_audit["source_common_item_id"].dropna())
        | set(attribute_audit["target_common_item_id"].dropna())
    )

    invalid_refs = audit_ids - known_ids

    record(
        "Attribute audit references exist in master",
        "FAIL" if invalid_refs else "PASS",
        len(invalid_refs),
        0
    )

conflicts_ok = check_columns(
    attribute_conflicts,
    [
        "source_common_item_id",
        "target_common_item_id",
        "attribute_name"
    ],
    "Attribute conflicts"
)

if conflicts_ok:
    record(
        "Open attribute conflict count",
        "INFO",
        len(attribute_conflicts),
        "Conflicts must be investigated"
    )


# =========================================================
# 11. KNOWN PROTOTYPE LIMITATIONS
# =========================================================

record(
    "Canonical UOM governance",
    "WARN",
    "Normalized source purchasing UOM",
    "Governed base UOM and verified conversion factors",
    "BOX, CASE and ROLL are not verified base units."
)

record(
    "Common Item ID persistence",
    "WARN",
    "Prototype-generated identifiers",
    "Persistent enterprise ID registry",
    "Production requires centrally governed ID allocation."
)

record(
    "Candidate recall validation",
    "WARN",
    "13 candidate pairs generated",
    "Recall measured against labelled reference pairs",
    "Sample execution does not prove complete candidate recall."
)


# =========================================================
# 12. REPORT GENERATION
# =========================================================

report = pd.DataFrame(results)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(
    REPORT_PATH,
    index=False,
    encoding="utf-8-sig"
)

counts = report["status"].value_counts().to_dict()

print("\n" + "=" * 60)
print("COMMON ITEM MASTER - PIPELINE VALIDATION")
print("=" * 60)

for key, label in [
    ("bronze", "Bronze records"),
    ("silver", "Silver records"),
    ("attributes", "Attribute records"),
    ("candidates", "Candidate pairs"),
    ("decisions", "Matching decisions"),
    ("master", "Common Item records"),
    ("crosswalk", "Crosswalk records"),
    ("review", "Review cases"),
    ("mapping_audit", "Mapping audit records"),
    ("attribute_audit", "Attribute audit records"),
    ("attribute_conflicts", "Attribute conflicts"),
]:
    print(f"{label:28}: {len(data[key])}")

print("\nValidation summary:")

for status in ["PASS", "WARN", "FAIL", "INFO"]:
    print(f"{status:>6}: {counts.get(status, 0)}")

print(f"\nDetailed report saved to:\n{REPORT_PATH}")

if counts.get("FAIL", 0) > 0:
    print("\nRESULT: VALIDATION FAILED")
    sys.exit(1)

print("\nRESULT: NO HARD INTEGRITY FAILURES DETECTED")
print("Warnings still require review before production.")
