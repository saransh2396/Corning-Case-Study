import random
import time
import pandas as pd

import src.matching.candidate_generation_v2 as cg


# ---------------------------------------------------------
# 1. Synthetic dataset generation
# ---------------------------------------------------------

random.seed(42)

CATEGORY_DESCRIPTIONS = {
    "BEARINGS": "deep groove ball bearing sealed radial bearing",
    "VALVES": "stainless steel ball valve pressure control",
    "TRANSFORMER": "electrical power transformer voltage conversion",
    "PNEUMATICS": "pneumatic air lubricator compressed air",
    "FASTENERS": "hex head bolt threaded fastener",
    "PUMPS": "hydraulic fluid pump flow pressure",
    "PPE": "nitrile protective safety gloves",
    "CABLE": "electrical copper power cable conductor"
}

SPECIFICATIONS = [
    "size 10 series 20",
    "size 12 series 30",
    "size 15 series 40",
    "rating 100 standard industrial",
    "rating 200 heavy duty",
    "model alpha type 1",
    "model beta type 2",
    "model gamma type 3",
    "grade stainless steel",
    "grade standard alloy",
    "specification 24 100",
    "specification 48 200"
]


def generate_synthetic_items(n):

    categories = list(CATEGORY_DESCRIPTIONS.keys())
    records = []

    for i in range(n):

        category = categories[i % len(categories)]

        description = (
            CATEGORY_DESCRIPTIONS[category]
            + " "
            + random.choice(SPECIFICATIONS)
            + " "
            + random.choice(SPECIFICATIONS)
        )

        records.append({
            "standardized_item_id": f"BENCH_{i:06d}",
            "normalized_description": description.upper(),
            "normalized_category": category,
            "normalized_manufacturer": "",
            "normalized_mpn": "",
            "source_record_id": f"SRC_{i:06d}",
            "source_system": f"ERP_{i % 5}",
            "source_item_id": f"ITEM_{i:06d}"
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------
# 2. Benchmark execution
# ---------------------------------------------------------

def run_benchmark(n):

    print("\n" + "=" * 60)
    print(f"BENCHMARK: {n:,} ITEMS")
    print("=" * 60)

    items = generate_synthetic_items(n)

    cg.ATTRIBUTE_PROFILES = {}

    candidate_store = {}

    start_time = time.perf_counter()

    cg.generate_tfidf_candidates(
        items,
        candidate_store
    )

    elapsed = time.perf_counter() - start_time

    candidates = pd.DataFrame(candidate_store.values())

    total_candidates = len(candidates)

    within_category = 0
    cross_category = 0

    if not candidates.empty:

        methods = candidates["candidate_generation_method"]

        within_category = methods.str.contains(
            "TFIDF_CHAR_NGRAM"
        ).sum()

        cross_category = methods.str.contains(
            "TFIDF_CROSS_CATEGORY"
        ).sum()

    print("\nBENCHMARK RESULTS")
    print("-" * 40)
    print(f"Items processed       : {n:,}")
    print(f"Total candidates      : {total_candidates:,}")
    print(f"Within-category pairs : {within_category:,}")
    print(f"Cross-category pairs  : {cross_category:,}")
    print(f"Execution time        : {elapsed:.2f} seconds")

    return {
        "dataset_size": n,
        "candidate_pairs": total_candidates,
        "within_category": within_category,
        "cross_category": cross_category,
        "execution_seconds": round(elapsed, 2)
    }


# ---------------------------------------------------------
# 3. Run benchmarks
# ---------------------------------------------------------

results = []

for size in [1000, 5000]:

    results.append(
        run_benchmark(size)
    )


# ---------------------------------------------------------
# 4. Final comparison
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n\nFINAL SCALABILITY COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))