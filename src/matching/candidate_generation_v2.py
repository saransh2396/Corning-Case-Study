"""
Candidate Generation v2
-----------------------
Generates potentially equivalent source-item pairs for downstream review.

Retrieval mechanisms:
1. Within-category TF-IDF character n-gram nearest neighbours.
2. Cross-category TF-IDF fallback with a stricter similarity threshold.
3. Exact normalized manufacturer + MPN retrieval, independent of category.

Important:
- Candidate generation is retrieval, not a final match decision.
- A cross-category candidate is deliberately marked CROSS_CATEGORY so the
  downstream comparison stage should route it to review, not auto-approve it.
- Attribute overlap is context only; critical conflicts are handled later.
"""

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SILVER_FILE = PROCESSED_DIR / "silver_item_standardized.csv"
BRONZE_FILE = PROCESSED_DIR / "bronze_item_source.csv"
ATTRIBUTE_FILE = PROCESSED_DIR / "item_attribute_value.csv"
OUTPUT_FILE = PROCESSED_DIR / "item_candidate_pairs.csv"

# More neighbours than the original top-5 setting. Tune using recall and
# candidate-volume measurements on a labelled validation set.
TOP_K_WITHIN_CATEGORY = 10
MIN_SIMILARITY_WITHIN_CATEGORY = 0.15

# Cross-category fallback is intentionally stricter to control noise.
TOP_K_CROSS_CATEGORY = 20
MIN_SIMILARITY_CROSS_CATEGORY = 0.30

MATCHING_RUN_ID = str(uuid4())
GENERATED_AT = datetime.now(timezone.utc).isoformat()

ATTRIBUTE_PROFILES = {}


# ---------------------------------------------------------
# 2. Load input datasets
# ---------------------------------------------------------

def load_data():
    required_files = [SILVER_FILE, BRONZE_FILE, ATTRIBUTE_FILE]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {file_path}"
            )

    return (
        pd.read_csv(SILVER_FILE),
        pd.read_csv(BRONZE_FILE),
        pd.read_csv(ATTRIBUTE_FILE)
    )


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

    items = silver_df.merge(
        bronze_df[
            ["source_record_id", "source_system", "source_item_id"]
        ],
        on="source_record_id",
        how="left",
        validate="one_to_one"
    )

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

    for column in ["attribute_name", "normalized_value"]:
        extracted[column] = (
            extracted[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
        )

    extracted = extracted[
        (extracted["attribute_name"] != "")
        & (extracted["normalized_value"] != "")
    ]

    extracted["attribute_token"] = (
        extracted["attribute_name"] + " " + extracted["normalized_value"]
    )

    return (
        extracted.groupby("standardized_item_id")["attribute_token"]
        .apply(set)
        .to_dict()
    )


# ---------------------------------------------------------
# 5. Attribute similarity context
# ---------------------------------------------------------

def calculate_attribute_similarity(profile_a, profile_b):
    profile_a = profile_a or set()
    profile_b = profile_b or set()

    if not profile_a or not profile_b:
        return 0.0, 0, ""

    shared = profile_a.intersection(profile_b)
    union = profile_a.union(profile_b)
    similarity = len(shared) / len(union) if union else 0.0

    return (
        round(similarity, 4),
        len(shared),
        " | ".join(sorted(shared))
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
    # Canonicalize by row index. This deduplicates pairs without losing
    # a pair retrieved in only one direction.
    index_a, index_b = sorted((int(index_a), int(index_b)))

    if index_a == index_b:
        return

    row_a = items.iloc[index_a]
    row_b = items.iloc[index_b]

    item_id_a = row_a["standardized_item_id"]
    item_id_b = row_b["standardized_item_id"]
    pair_key = (item_id_a, item_id_b)

    manufacturer_a = row_a["normalized_manufacturer"]
    manufacturer_b = row_b["normalized_manufacturer"]
    mpn_a = row_a["normalized_mpn"]
    mpn_b = row_b["normalized_mpn"]

    manufacturer_match = bool(manufacturer_a) and (
        manufacturer_a == manufacturer_b
    )
    mpn_match = bool(mpn_a) and (mpn_a == mpn_b)
    exact_identifier_match = manufacturer_match and mpn_match

    category_a = row_a["normalized_category"]
    category_b = row_b["normalized_category"]
    same_category = bool(category_a) and category_a == category_b

    # Preserve the legacy field for downstream compatibility. Cross-category
    # pairs get a sentinel so category-specific matching rules do not
    # accidentally treat one side's category as applying to both items.
    pair_category = category_a if same_category else "CROSS_CATEGORY"

    profile_a = ATTRIBUTE_PROFILES.get(item_id_a, set())
    profile_b = ATTRIBUTE_PROFILES.get(item_id_b, set())
    attr_score, shared_count, shared_attributes = (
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
            "normalized_category": pair_category,
            "normalized_category_a": category_a,
            "normalized_category_b": category_b,
            "description_a": row_a["normalized_description"],
            "description_b": row_b["normalized_description"],
            "manufacturer_a": manufacturer_a,
            "manufacturer_b": manufacturer_b,
            "mpn_a": mpn_a,
            "mpn_b": mpn_b,
            "manufacturer_match": manufacturer_match,
            "mpn_match": mpn_match,
            "exact_manufacturer_mpn_match": exact_identifier_match,
            "retrieval_similarity_score": float(retrieval_similarity),
            "attribute_similarity_score": attr_score,
            "shared_attribute_count": shared_count,
            "shared_attributes": shared_attributes,
            "candidate_generation_method": retrieval_method,
            "candidate_status": "GENERATED",
            "generated_at": GENERATED_AT
        }
    else:
        existing = candidate_store[pair_key]
        existing["retrieval_similarity_score"] = max(
            existing["retrieval_similarity_score"],
            float(retrieval_similarity)
        )
        methods = set(
            existing["candidate_generation_method"].split("+")
        )
        methods.add(retrieval_method)
        existing["candidate_generation_method"] = "+".join(sorted(methods))


# ---------------------------------------------------------
# 7. TF-IDF nearest-neighbour retrieval
# ---------------------------------------------------------

def _retrieve_tfidf_group(
    items,
    candidate_store,
    group,
    retrieval_method,
    top_k,
    min_similarity,
    cross_category_only=False
):
    if len(group) < 2:
        return

    group = group.copy()
    descriptions = group["normalized_description"].tolist()

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
        sublinear_tf=True
    )
    tfidf_matrix = vectorizer.fit_transform(descriptions)

    # NearestNeighbors avoids materializing a full dense cosine matrix.
    n_neighbors = min(len(group), top_k + 1)
    nn = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="cosine",
        algorithm="brute"
    )
    nn.fit(tfidf_matrix)
    distances, neighbor_indices = nn.kneighbors(tfidf_matrix)

    original_indices = group.index.to_list()

    for local_i, (row_distances, row_neighbors) in enumerate(
        zip(distances, neighbor_indices)
    ):
        original_i = original_indices[local_i]

        accepted = 0
        for distance, local_j in zip(row_distances, row_neighbors):
            original_j = original_indices[int(local_j)]

            if original_i == original_j:
                continue

            similarity = 1.0 - float(distance)
            if similarity < min_similarity:
                # Neighbours are returned in ascending distance order.
                break

            if cross_category_only:
                category_i = items.iloc[original_i]["normalized_category"]
                category_j = items.iloc[original_j]["normalized_category"]
                if not category_i or not category_j or category_i == category_j:
                    continue

            add_candidate(
                candidate_store=candidate_store,
                items=items,
                index_a=original_i,
                index_b=original_j,
                retrieval_method=retrieval_method,
                retrieval_similarity=round(similarity, 4)
            )
            accepted += 1

            if accepted >= top_k:
                break


def generate_tfidf_candidates(items, candidate_store):
    print("\nGenerating within-category TF-IDF candidates...")

    valid_items = items[
        (items["normalized_category"] != "")
        & (items["normalized_description"] != "")
    ]

    for _, group in valid_items.groupby("normalized_category", sort=False):
        _retrieve_tfidf_group(
            items=items,
            candidate_store=candidate_store,
            group=group,
            retrieval_method="TFIDF_CHAR_NGRAM",
            top_k=TOP_K_WITHIN_CATEGORY,
            min_similarity=MIN_SIMILARITY_WITHIN_CATEGORY
        )

    print("\nGenerating cross-category TF-IDF fallback candidates...")

    global_valid = items[
        items["normalized_description"] != ""
    ]

    _retrieve_tfidf_group(
        items=items,
        candidate_store=candidate_store,
        group=global_valid,
        retrieval_method="TFIDF_CROSS_CATEGORY",
        top_k=TOP_K_CROSS_CATEGORY,
        min_similarity=MIN_SIMILARITY_CROSS_CATEGORY,
        cross_category_only=True
    )

    tfidf_pair_count = sum(
        "TFIDF_CHAR_NGRAM" in c["candidate_generation_method"]
        for c in candidate_store.values()
    )
    cross_category_count = sum(
        "TFIDF_CROSS_CATEGORY" in c["candidate_generation_method"]
        for c in candidate_store.values()
    )

    print(f"Within-category TF-IDF pairs: {tfidf_pair_count}")
    print(f"Cross-category fallback pairs: {cross_category_count}")


# ---------------------------------------------------------
# 8. Exact manufacturer + MPN retrieval
# ---------------------------------------------------------

def generate_identifier_candidates(items, candidate_store):
    print("\nGenerating exact manufacturer + MPN candidates...")

    eligible = items[
        (items["normalized_manufacturer"] != "")
        & (items["normalized_mpn"] != "")
    ]

    # Category is deliberately excluded from the grouping key. Exact
    # manufacturer + MPN agreement can expose category-mapping errors.
    for _, group in eligible.groupby(
        ["normalized_manufacturer", "normalized_mpn"],
        dropna=False,
        sort=False
    ):
        if len(group) < 2:
            continue

        indices = group.index.tolist()
        for position, index_a in enumerate(indices):
            for index_b in indices[position + 1:]:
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
    print("COMMON ITEM MASTER - CANDIDATE GENERATION V2")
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

    generate_tfidf_candidates(items, candidate_store)
    generate_identifier_candidates(items, candidate_store)

    candidates_df = pd.DataFrame(candidate_store.values())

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

    candidates_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("CANDIDATE GENERATION V2 SUMMARY")
    print("=" * 65)
    print(f"Items processed: {len(items)}")
    print(f"Candidate pairs generated: {len(candidates_df)}")
    print("\nGeneration methods:")
    print(candidates_df["candidate_generation_method"].value_counts())
    print("\nExact manufacturer + MPN pairs:")
    print(int(candidates_df["exact_manufacturer_mpn_match"].sum()))
    print("\nCross-category pairs:")
    print(int(candidates_df["normalized_category"].eq("CROSS_CATEGORY").sum()))
    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
