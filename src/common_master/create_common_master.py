
from pathlib import Path
from datetime import datetime, timezone
import json
import uuid

import pandas as pd


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SILVER_FILE = PROCESSED_DIR / "silver_item_standardized.csv"
BRONZE_FILE = PROCESSED_DIR / "bronze_item_source.csv"
ATTRIBUTE_FILE = PROCESSED_DIR / "item_attribute_value.csv"
CANDIDATE_FILE = PROCESSED_DIR / "item_candidate_pairs.csv"
DECISION_FILE = PROCESSED_DIR / "item_matching_decisions.csv"

MASTER_OUTPUT = PROCESSED_DIR / "item_common_master.csv"
CROSSWALK_OUTPUT = PROCESSED_DIR / "item_crosswalk.csv"
REVIEW_OUTPUT = PROCESSED_DIR / "item_review_queue.csv"


# =========================================================
# 2. INPUT SCHEMA VALIDATION
# =========================================================

REQUIRED_COLUMNS = {
    "silver": {
        "standardized_item_id",
        "source_record_id",
        "normalized_description",
        "normalized_manufacturer",
        "normalized_mpn",
        "normalized_category",
        "normalized_uom",
    },
    "bronze": {
        "source_record_id",
        "source_system",
        "source_item_id",
        "raw_description",
    },
    "attributes": {
        "standardized_item_id",
        "attribute_name",
        "normalized_value",
        "attribute_status",
    },
    "candidates": {
        "candidate_id",
        "standardized_item_id_a",
        "standardized_item_id_b",
    },
    "decisions": {
        "candidate_id",
        "standardized_item_id_a",
        "standardized_item_id_b",
        "matching_decision",
        "decision_reason",
    },
}


def load_csv(path, label):

    if not path.exists():
        raise FileNotFoundError(
            f"{label} file not found: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def validate_columns(df, required, label):

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{label} is missing columns: {sorted(missing)}"
        )


def load_inputs():

    silver = load_csv(SILVER_FILE, "Silver")
    bronze = load_csv(BRONZE_FILE, "Bronze")
    attributes = load_csv(ATTRIBUTE_FILE, "Attributes")
    candidates = load_csv(CANDIDATE_FILE, "Candidates")
    decisions = load_csv(DECISION_FILE, "Decisions")

    inputs = {
        "silver": silver,
        "bronze": bronze,
        "attributes": attributes,
        "candidates": candidates,
        "decisions": decisions,
    }

    for label, df in inputs.items():
        validate_columns(
            df,
            REQUIRED_COLUMNS[label],
            label
        )

    return inputs


# =========================================================
# 3. GENERAL UTILITIES
# =========================================================

def is_missing(value):

    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass

    return str(value).strip() == ""


def clean_value(value):

    if is_missing(value):
        return None

    return str(value).strip()


def unique_values(values):

    result = []

    for value in values:

        value = clean_value(value)

        if value is not None and value not in result:
            result.append(value)

    return result


def new_id():

    return str(uuid.uuid4())


def current_timestamp():

    return datetime.now(timezone.utc).isoformat()


# =========================================================
# 4. GROUP ITEMS USING ONLY AUTO_MATCH DECISIONS
# =========================================================

class UnionFind:

    def __init__(self, items):

        self.parent = {
            item: item
            for item in items
        }

    def find(self, item):

        if self.parent[item] != item:
            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, item_a, item_b):

        root_a = self.find(item_a)
        root_b = self.find(item_b)

        if root_a != root_b:
            self.parent[root_b] = root_a

    def get_groups(self):

        groups = {}

        for item in self.parent:

            root = self.find(item)

            groups.setdefault(root, []).append(item)

        return [
            sorted(group)
            for group in groups.values()
        ]


def create_item_groups(silver, decisions):

    item_ids = (
        silver["standardized_item_id"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if len(item_ids) != len(silver):
        raise ValueError(
            "Silver contains missing or duplicate standardized item IDs."
        )

    union_find = UnionFind(item_ids)

    auto_matches = decisions[
        decisions["matching_decision"] == "AUTO_MATCH"
    ]

    for _, row in auto_matches.iterrows():

        item_a = str(row["standardized_item_id_a"])
        item_b = str(row["standardized_item_id_b"])

        if item_a not in union_find.parent:
            raise ValueError(
                f"Unknown standardized item ID: {item_a}"
            )

        if item_b not in union_find.parent:
            raise ValueError(
                f"Unknown standardized item ID: {item_b}"
            )

        union_find.union(item_a, item_b)

    groups = union_find.get_groups()

    return groups


# =========================================================
# 5. ATTRIBUTE PROFILE FOR COMMON ITEMS
# =========================================================

def create_attribute_profiles(attributes):

    profiles = {}

    for _, row in attributes.iterrows():

        item_id = str(row["standardized_item_id"])
        attribute_name = clean_value(row["attribute_name"])

        if attribute_name is None:
            continue

        status = clean_value(
            row["attribute_status"]
        )

        if status != "EXTRACTED":
            continue

        value = clean_value(
            row["normalized_value"]
        )

        if value is None:
            continue

        profiles.setdefault(item_id, {})

        profiles[item_id].setdefault(
            attribute_name,
            []
        )

        if value not in profiles[item_id][attribute_name]:
            profiles[item_id][attribute_name].append(value)

    return profiles


def combine_group_attributes(group, profiles):

    combined = {}

    attribute_names = set()

    for item_id in group:

        attribute_names.update(
            profiles.get(item_id, {}).keys()
        )

    for attribute_name in sorted(attribute_names):

        values = []

        for item_id in group:

            values.extend(
                profiles.get(item_id, {}).get(
                    attribute_name,
                    []
                )
            )

        values = sorted(set(values))

        if len(values) == 1:
            combined[attribute_name] = values[0]

        elif len(values) > 1:
            combined[attribute_name] = values

    return combined


# =========================================================
# 6. COMMON ITEM DESCRIPTION AND IDENTIFIERS
# =========================================================

ITEM_TYPE_BY_CATEGORY = {
    "BEARINGS": "BEARING",
    "VALVES": "VALVE",
    "TRANSFORMER": "TRANSFORMER",
    "PNEUMATICS": "PNEUMATIC COMPONENT",
    "FASTENERS": "FASTENER",
    "PUMPS": "PUMP",
    "PPE": "PERSONAL PROTECTIVE EQUIPMENT",
    "CABLE": "ELECTRICAL CABLE",
}


def choose_canonical_description(group, silver_lookup):

    descriptions = []

    for item_id in group:

        description = clean_value(
            silver_lookup.loc[item_id, "normalized_description"]
        )

        if description:
            descriptions.append(description)

    if not descriptions:
        return None

    # Prefer the most informative available normalized description.
    # This is a prototype selection rule, not an approved taxonomy rule.
    return sorted(
        descriptions,
        key=lambda value: (-len(value), value)
    )[0]


def choose_single_value(group, silver_lookup, column):

    values = []

    for item_id in group:

        value = clean_value(
            silver_lookup.loc[item_id, column]
        )

        if value is not None and value not in values:
            values.append(value)

    if len(values) == 1:
        return values[0]

    if len(values) == 0:
        return None

    # Do not silently select between conflicting identifiers.
    return None


def create_common_item_record(
    group,
    silver_lookup,
    profiles,
    timestamp
):

    first_item = group[0]

    category = clean_value(
        silver_lookup.loc[first_item, "normalized_category"]
    )

    item_type = ITEM_TYPE_BY_CATEGORY.get(
        str(category).upper(),
        category
    )

    common_item_id = f"CI-{first_item}"

    return {

        "common_item_id": common_item_id,

        "canonical_description": choose_canonical_description(
            group,
            silver_lookup
        ),

        "item_type": item_type,

        "category_id": category,

        "family_id": None,

        "manufacturer": choose_single_value(
            group,
            silver_lookup,
            "normalized_manufacturer"
        ),

        "mpn": choose_single_value(
            group,
            silver_lookup,
            "normalized_mpn"
        ),

        "canonical_uom": choose_single_value(
            group,
            silver_lookup,
            "normalized_uom"
        ),

        "critical_attributes": json.dumps(
            combine_group_attributes(group, profiles),
            ensure_ascii=False
        ),

        "master_status": "PROVISIONAL",

        "created_at": timestamp,

        "updated_at": timestamp,

    }


# =========================================================
# 7. CREATE COMMON ITEM MASTER
# =========================================================

def create_common_master(
    groups,
    silver,
    profiles,
    timestamp
):

    silver_lookup = silver.set_index(
        "standardized_item_id"
    )

    master_rows = []
    item_to_common = {}
    group_size_lookup = {}

    for group in sorted(groups, key=lambda values: values[0]):

        record = create_common_item_record(
            group,
            silver_lookup,
            profiles,
            timestamp
        )

        master_rows.append(record)

        common_item_id = record["common_item_id"]

        for item_id in group:

            item_to_common[item_id] = common_item_id
            group_size_lookup[item_id] = len(group)

    master = pd.DataFrame(master_rows)

    return master, item_to_common, group_size_lookup


# =========================================================
# 8. CREATE SOURCE-TO-COMMON-ITEM CROSSWALK
# =========================================================

def create_crosswalk(
    silver,
    bronze,
    item_to_common,
    group_size_lookup,
    timestamp
):

    bronze_lookup = bronze.set_index(
        "source_record_id"
    )

    crosswalk_rows = []

    for _, row in silver.iterrows():

        item_id = str(row["standardized_item_id"])
        source_record_id = row["source_record_id"]

        if source_record_id not in bronze_lookup.index:
            raise ValueError(
                f"Source record missing from Bronze: {source_record_id}"
            )

        group_size = group_size_lookup[item_id]

        if group_size > 1:

            mapping_method = "ATTRIBUTE_RULE_AUTO_MATCH"

        else:

            mapping_method = "PROVISIONAL_SINGLETON"

        crosswalk_rows.append({

            "crosswalk_id": new_id(),

            "source_record_id": source_record_id,

            "common_item_id": item_to_common[item_id],

            "mapping_status": "PROVISIONAL",

            "mapping_method": mapping_method,

            "mapping_confidence": None,

            "valid_from": timestamp,

            "valid_to": None,

            "is_current": True,

            "approved_by": None,

            "approved_at": None,

            "created_at": timestamp,

        })

    return pd.DataFrame(crosswalk_rows)


# =========================================================
# 9. CREATE MANUAL REVIEW QUEUE
# =========================================================

def create_review_queue(
    decisions,
    silver,
    timestamp
):

    silver_lookup = silver.set_index(
        "standardized_item_id"
    )

    review_cases = decisions[
        decisions["matching_decision"] == "MANUAL_REVIEW"
    ]

    review_rows = []

    for _, row in review_cases.iterrows():

        item_a = str(row["standardized_item_id_a"])
        item_b = str(row["standardized_item_id_b"])

        source_record_a = silver_lookup.loc[
            item_a,
            "source_record_id"
        ]

        source_record_b = silver_lookup.loc[
            item_b,
            "source_record_id"
        ]

        mismatch_count = row.get(
            "mismatched_attribute_count",
            0
        )

        try:
            mismatch_count = int(mismatch_count)
        except (TypeError, ValueError):
            mismatch_count = 0

        priority = (
            "HIGH"
            if mismatch_count > 0
            else "MEDIUM"
        )

        review_rows.append({

            "review_id": new_id(),

            # One review case per candidate pair.
            # Item A is the primary source-record reference.
            "source_record_id": source_record_a,

            "candidate_id": row["candidate_id"],

            "review_reason": row["decision_reason"],

            "review_priority": priority,

            "assigned_to": None,

            "review_status": "OPEN",

            "review_decision": None,

            "review_comments": (
                f"Candidate pair: {item_a} and {item_b}. "
                f"Source records: {source_record_a} and "
                f"{source_record_b}. "
                "Human technical assessment required."
            ),

            "reviewed_at": None,

            "created_at": timestamp,

        })

    return pd.DataFrame(review_rows)


# =========================================================
# 10. VALIDATION
# =========================================================

def validate_outputs(
    silver,
    master,
    crosswalk,
    review_queue,
    decisions
):

    # Every Silver item must be represented in a Common Item group.
    assert len(master) > 0

    assert len(crosswalk) == len(silver)

    assert crosswalk["source_record_id"].nunique() == len(silver)

    assert crosswalk["common_item_id"].notna().all()

    assert crosswalk["common_item_id"].isin(
        master["common_item_id"]
    ).all()

    assert master["common_item_id"].is_unique

    # Only AUTO_MATCH groups may contain more than one item.
    expected_auto_matches = decisions[
        decisions["matching_decision"] == "AUTO_MATCH"
    ]

    expected_auto_members = set()

    for _, row in expected_auto_matches.iterrows():

        expected_auto_members.add(
            str(row["standardized_item_id_a"])
        )

        expected_auto_members.add(
            str(row["standardized_item_id_b"])
        )

    merged_crosswalk = crosswalk[
        crosswalk["mapping_method"] == "ATTRIBUTE_RULE_AUTO_MATCH"
    ]

    if len(merged_crosswalk) > 0:

        assert merged_crosswalk["source_record_id"].nunique() == len(
            expected_auto_members
        )

    # Every manual-review candidate should have a review case.
    expected_reviews = len(
        decisions[
            decisions["matching_decision"] == "MANUAL_REVIEW"
        ]
    )

    assert len(review_queue) == expected_reviews

    # Rejected candidates must not be merged by this module.
    rejected = decisions[
        decisions["matching_decision"] == "REJECT_MATCH"
    ]

    crosswalk_item_lookup = crosswalk.merge(
        silver[
            ["standardized_item_id", "source_record_id"]
        ],
        on="source_record_id",
        how="left"
    ).set_index("standardized_item_id")["common_item_id"]

    for _, row in rejected.iterrows():

        item_a = str(row["standardized_item_id_a"])
        item_b = str(row["standardized_item_id_b"])

        assert crosswalk_item_lookup[item_a] != (
            crosswalk_item_lookup[item_b]
        ), (
            f"Rejected pair incorrectly merged: "
            f"{item_a}, {item_b}"
        )

    # Master and crosswalk must account for all source records.
    assert len(crosswalk) == len(bronze_source_ids := silver["source_record_id"].unique())

    assert set(crosswalk["source_record_id"]) == set(
        silver_source_ids := silver["source_record_id"].unique()
    )

    print("\nValidation checks passed.")

    print(f"Silver source records: {len(silver)}")
    print(f"Common Item records: {len(master)}")
    print(f"Crosswalk records: {len(crosswalk)}")
    print(f"Manual review cases: {len(review_queue)}")


# =========================================================
# 11. MAIN EXECUTION
# =========================================================

def main():

    print("Loading project data...")

    inputs = load_inputs()

    silver = inputs["silver"]
    bronze = inputs["bronze"]
    attributes = inputs["attributes"]
    candidates = inputs["candidates"]
    decisions = inputs["decisions"]

    print(f"Silver items: {len(silver)}")
    print(f"Bronze source records: {len(bronze)}")
    print(f"Attribute records: {len(attributes)}")
    print(f"Candidate pairs: {len(candidates)}")
    print(f"Matching decisions: {len(decisions)}")

    # Confirm that decisions cover the candidate set exactly once.
    if decisions["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate candidate IDs found in matching decisions."
        )

    if set(candidates["candidate_id"]) != set(
        decisions["candidate_id"]
    ):
        raise ValueError(
            "Candidate IDs and decision IDs do not match."
        )

    timestamp = current_timestamp()

    print("\nCreating item groups...")

    groups = create_item_groups(
        silver,
        decisions
    )

    print(f"Standardized items: {len(silver)}")
    print(f"Provisional Common Item groups: {len(groups)}")

    print("\nBuilding attribute profiles...")

    profiles = create_attribute_profiles(
        attributes
    )

    print(f"Attribute profiles: {len(profiles)}")

    print("\nCreating Common Item Master...")

    master, item_to_common, group_sizes = create_common_master(
        groups,
        silver,
        profiles,
        timestamp
    )

    print("\nCreating source-to-common-item crosswalk...")

    crosswalk = create_crosswalk(
        silver,
        bronze,
        item_to_common,
        group_sizes,
        timestamp
    )

    print("\nCreating manual review queue...")

    review_queue = create_review_queue(
        decisions,
        silver,
        timestamp
    )

    print("\nValidating outputs...")

    validate_outputs(
        silver,
        master,
        crosswalk,
        review_queue,
        decisions
    )

    # -----------------------------------------------------
    # Save output files
    # -----------------------------------------------------

    master.to_csv(
        MASTER_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    crosswalk.to_csv(
        CROSSWALK_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    review_queue.to_csv(
        REVIEW_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 55)
    print("COMMON ITEM MASTER CREATION SUMMARY")
    print("=" * 55)

    print(f"Source items: {len(silver)}")
    print(f"Common Item records: {len(master)}")
    print(f"Crosswalk records: {len(crosswalk)}")
    print(f"Manual review cases: {len(review_queue)}")

    print("\nMapping methods:")

    print(
        crosswalk["mapping_method"]
        .value_counts()
        .to_string()
    )

    print("\nOutput files:")

    print(f"1. {MASTER_OUTPUT}")
    print(f"2. {CROSSWALK_OUTPUT}")
    print(f"3. {REVIEW_OUTPUT}")

    print("\nCommon Item Master creation completed.")


if __name__ == "__main__":
    main()
