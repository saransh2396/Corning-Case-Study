
"""
Candidate Generation
--------------------
Generates potentially equivalent source-item pairs.

Candidate generation is a retrieval stage, not a final matching decision.
It identifies plausible pairs using:
    1. Category blocking
    2. TF-IDF character n-gram similarity
    3. Exact normalized manufacturer + MPN

Extracted attributes provide comparison context only.
Critical attribute conflicts are evaluated in the next matching stage.

Inputs:
    data/processed/silver_item_standardized.csv
    data/processed/bronze_item_source.csv
    data/processed/item_attribute_value.csv

Output:
    data/processed/item_candidate_pairs.csv
"""

from pathlib import Path
from itertools import combinations
from uuid import uuid4
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SILVER_FILE = PROCESSED_DIR / "silver_item_standardized.csv"
BRONZE_FILE = PROCESSED_DIR / "bronze_item_source.csv"
ATTRIBUTE_FILE = PROCESSED_DIR / "item_attribute_value.csv"

OUTPUT_FILE = PROCESSED_DIR / "item_candidate_pairs.csv"

TOP_K = 5
MIN_SIMILARITY = 0.15

MATCHING_RUN_ID = str(uuid4())
GENERATED_AT = datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------
# 2. Load input datasets
# ---------------------------------------------------------

def load_data():

    required_files = [
        SILVER_FILE,
        BRONZE_FILE,
        ATTRIBUTE_FILE
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {file_path}"
            )

    silver_df = pd.read_csv(SILVER_FILE)
    bronze_df = pd.read_csv(BRONZE_FILE)
    attributes_df = pd.read_csv(ATTRIBUTE_FILE)

    return silver_df, bronze_df, attributes_df


# ---------------------------------------------------------
# 3. Prepare standardized item records
# ---------------------------------------------------------

def prepare_item_data(silver_df, bronze_df):

    required_silver = {
        "standardized_item_id",
        "source_record_id",
        "normalized_description",
        "normalized_manufacturer",
        "normalized_mpn",
        "normalized_category"
    }

    required_bronze = {
        "source_record_id",
        "source_system",
        "source_item_id"
    }

    missing_silver = required_silver - set(silver_df.columns)
    missing_bronze = required_bronze - set(bronze_df.columns)

    if missing_silver:
        raise ValueError(
            f"Missing Silver columns: {sorted(missing_silver)}"
        )

    if missing_bronze:
        raise ValueError(
            f"Missing Bronze columns: {sorted(missing_bronze)}"
        )

    # Attach original source-system information.
    items = silver_df.merge(
        bronze_df[
            [
                "source_record_id",
                "source_system",
                "source_item_id"
            ]
        ],
        on="source_record_id",
        how="left",
        validate="one_to_one"
    )

    # Standardize comparison fields without changing source data.
    comparison_columns = [
        "normalized_description",
        "normalized_manufacturer",
        "normalized_mpn",
        "normalized_category"
    ]

    for column in comparison_columns:
        items[column] = (
            items[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
        )

    items = items.reset_index(drop=True)

    if items["standardized_item_id"].duplicated().any():
        raise ValueError(
            "standardized_item_id must be unique in Silver data."
        )

    return items


# ---------------------------------------------------------
# 4. Prepare extracted attribute profiles
# ---------------------------------------------------------

def prepare_attribute_profiles(attributes_df):

    required_columns = {
        "standardized_item_id",
        "attribute_name",
        "normalized_value",
        "attribute_status"
    }

    missing_columns = required_columns - set(attributes_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing attribute columns: {sorted(missing_columns)}"
        )

    extracted = attributes_df[
        attributes_df["attribute_status"].eq("EXTRACTED")
    ].copy()

    extracted["attribute_name"] = (
        extracted["attribute_name"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    extracted["normalized_value"] = (
        extracted["normalized_value"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Ignore empty extracted values.
    extracted = extracted[
        (extracted["attribute_name"] != "") &
        (extracted["normalized_value"] != "")
    ]

    # Represent attributes as name-value pairs.
    extracted["attribute_token"] = (
        extracted["attribute_name"]
        + " "
        + extracted["normalized_value"]
    )

    profiles = (
        extracted.groupby("standardized_item_id")[
            "attribute_token"
        ]
        .apply(set)
        .to_dict()
    )

    return profiles


# ---------------------------------------------------------
# 5. Attribute similarity
# ---------------------------------------------------------

def calculate_attribute_similarity(profile_a, profile_b):

    profile_a = profile_a or set()
    profile_b = profile_b or set()

    if not profile_a or not profile_b:
        return 0.0, 0, ""

    shared = profile_a.intersection(profile_b)
    union = profile_a.union(profile_b)

    similarity = len(shared) / len(union) if union else 0.0

    shared_attributes = " | ".join(sorted(shared))

    return (
        round(similarity, 4),
        len(shared),
        shared_attributes
    )


# ---------------------------------------------------------
# 6. Candidate pair storage
# ---------------------------------------------------------

def add_candidate(
    candidate_store,
    items,
    index_a,
    index_b,
    retrieval_method,
    retrieval_similarity
):

    # Consistent ordering prevents duplicate pairs.
    index_a, index_b = sorted([index_a, index_b])

    row_a = items.iloc[index_a]
    row_b = items.iloc[index_b]

    item_id_a = row_a["standardized_item_id"]
    item_id_b = row_b["standardized_item_id"]

    pair_key = (item_id_a, item_id_b)

    manufacturer_a = row_a["normalized_manufacturer"]
    manufacturer_b = row_b["normalized_manufacturer"]

    mpn_a = row_a["normalized_mpn"]
    mpn_b = row_b["normalized_mpn"]

    manufacturer_match = (
        bool(manufacturer_a)
        and manufacturer_a == manufacturer_b
    )

    mpn_match = (
        bool(mpn_a)
        and mpn_a == mpn_b
    )

    exact_identifier_match = (
        manufacturer_match and mpn_match
    )

    # Attribute overlap is retrieval context, not a decision.
    profile_a = ATTRIBUTE_PROFILES.get(item_id_a, set())
    profile_b = ATTRIBUTE_PROFILES.get(item_id_b, set())

    attribute_similarity, shared_count, shared_attributes = (
        calculate_attribute_similarity(profile_a, profile_b)
    )

    if pair_key not in candidate_store:

        candidate_store[pair_key] = {
            "candidate_id": str(uuid4()),

            "matching_run_id": MATCHING_RUN_ID,

            "standardized_item_id_a": item_id_a,
            "standardized_item_id_b": item_id_b,

            "source_record_id_a": row_a["source_record_id"],
            "source_record_id_b": row_b["source_record_id"],

            "source_system_a": row_a["source_system"],
            "source_system_b": row_b["source_system"],

            "source_item_id_a": row_a["source_item_id"],
            "source_item_id_b": row_b["source_item_id"],

            "normalized_category": row_a["normalized_category"],

            "description_a": row_a["normalized_description"],
            "description_b": row_b["normalized_description"],

            "manufacturer_a": manufacturer_a,
            "manufacturer_b": manufacturer_b,

            "mpn_a": mpn_a,
            "mpn_b": mpn_b,

            "manufacturer_match": manufacturer_match,
            "mpn_match": mpn_match,
            "exact_manufacturer_mpn_match": exact_identifier_match,

            "retrieval_similarity_score": retrieval_similarity,

            "attribute_similarity_score": attribute_similarity,
            "shared_attribute_count": shared_count,
            "shared_attributes": shared_attributes,

            "candidate_generation_method": retrieval_method,

            "candidate_status": "GENERATED",

            "generated_at": GENERATED_AT
        }

    else:

        existing = candidate_store[pair_key]

        # Keep the strongest retrieval similarity.
        existing["retrieval_similarity_score"] = max(
            existing["retrieval_similarity_score"],
            retrieval_similarity
        )

        # Combine retrieval methods without duplication.
        methods = set(
            existing["candidate_generation_method"].split("+")
        )

        methods.add(retrieval_method)

        existing["candidate_generation_method"] = "+".join(
            sorted(methods)
        )


# ---------------------------------------------------------
# 7. TF-IDF candidate retrieval
# ---------------------------------------------------------


def generate_tfidf_candidates(items, candidate_store):

    print("\nGenerating TF-IDF candidates...")

    # Category blocking: compare items only within the same category.
    valid_items = items[
        (items["normalized_category"] != "") &
        (items["normalized_description"] != "")
    ]

    for category, group in valid_items.groupby(
        "normalized_category"
    ):

        group = group.reset_index()

        if len(group) < 2:
            continue

        descriptions = group["normalized_description"].tolist()

        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=1,
            sublinear_tf=True
        )

        tfidf_matrix = vectorizer.fit_transform(descriptions)

        similarity_matrix = cosine_similarity(tfidf_matrix)

        for i in range(len(group)):

            # Exclude comparison with itself.
            similarity_matrix[i, i] = -1

            # Retrieve the top K nearest neighbours.
            neighbor_indices = np.argsort(
                similarity_matrix[i]
            )[::-1][:TOP_K]

            for j in neighbor_indices:

                # Avoid duplicate unordered pairs.
                if j <= i:
                    continue

                similarity = float(similarity_matrix[i, j])

                if similarity < MIN_SIMILARITY:
                    continue

                original_index_a = group.loc[i, "index"]
                original_index_b = group.loc[j, "index"]

                add_candidate(
                    candidate_store=candidate_store,
                    items=items,
                    index_a=original_index_a,
                    index_b=original_index_b,
                    retrieval_method="TFIDF_CHAR_NGRAM",
                    retrieval_similarity=round(similarity, 4)
                )

    # This calculation and print must remain inside the function.
    tfidf_pair_count = sum(
        "TFIDF_CHAR_NGRAM" in candidate[
            "candidate_generation_method"
        ]
        for candidate in candidate_store.values()
    )

    print(f"TF-IDF candidate pairs: {tfidf_pair_count}")


# ---------------------------------------------------------
# 8. Exact manufacturer + MPN retrieval
# ---------------------------------------------------------

def generate_identifier_candidates(items, candidate_store):

    print("\nGenerating exact manufacturer + MPN candidates...")

    eligible = items[
        (items["normalized_manufacturer"] != "") &
        (items["normalized_mpn"] != "")
    ]

    for _, group in eligible.groupby(
        [
            "normalized_category",
            "normalized_manufacturer",
            "normalized_mpn"
        ],
        dropna=False
    ):

        if len(group) < 2:
            continue

        indices = group.index.tolist()

        for index_a, index_b in combinations(indices, 2):

            add_candidate(
                candidate_store=candidate_store,
                items=items,
                index_a=index_a,
                index_b=index_b,
                retrieval_method="EXACT_MANUFACTURER_MPN",
                retrieval_similarity=0.0
            )

    print("Exact identifier retrieval completed.")


# ---------------------------------------------------------
# 9. Main execution
# ---------------------------------------------------------

def main():

    global ATTRIBUTE_PROFILES

    print("=" * 65)
    print("COMMON ITEM MASTER - CANDIDATE GENERATION")
    print("=" * 65)

    silver_df, bronze_df, attributes_df = load_data()

    print(f"Silver records: {len(silver_df)}")
    print(f"Bronze records: {len(bronze_df)}")
    print(f"Attribute records: {len(attributes_df)}")

    items = prepare_item_data(silver_df, bronze_df)

    ATTRIBUTE_PROFILES = prepare_attribute_profiles(attributes_df)

    print(f"Prepared items: {len(items)}")
    print(f"Attribute profiles: {len(ATTRIBUTE_PROFILES)}")

    candidate_store = {}

    # Retrieval method 1: text similarity.
    generate_tfidf_candidates(
        items,
        candidate_store
    )

    # Retrieval method 2: exact manufacturer + MPN.
    generate_identifier_candidates(
        items,
        candidate_store
    )

    # Convert candidate dictionary into a DataFrame.
    candidates_df = pd.DataFrame(
        candidate_store.values()
    )

    if candidates_df.empty:
        print("\nNo candidate pairs generated.")
        candidates_df.to_csv(OUTPUT_FILE, index=False)
        return

    candidates_df = candidates_df.sort_values(
        by=[
            "exact_manufacturer_mpn_match",
            "retrieval_similarity_score"
        ],
        ascending=[False, False]
    ).reset_index(drop=True)

    candidates_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("CANDIDATE GENERATION SUMMARY")
    print("=" * 65)

    print(f"Items processed: {len(items)}")
    print(f"Candidate pairs generated: {len(candidates_df)}")

    print("\nGeneration methods:")
    print(
        candidates_df["candidate_generation_method"]
        .value_counts()
    )

    print("\nExact manufacturer + MPN pairs:")
    print(
        candidates_df[
            "exact_manufacturer_mpn_match"
        ].sum()
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":

    ATTRIBUTE_PROFILES = {}

    main()
