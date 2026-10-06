import os
import numpy as np
import pandas as pd
from collections import Counter
from scipy.sparse import load_npz
from sklearn.metrics import pairwise_distances


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

GENERATED_FEATURES = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "threshold_analysis",
    "generated_features_best_threshold.npy"
)

GENERATED_FAMILY_IDS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "generated_family_ids.npy"
)

GENERATED_VARIANT_IDS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "generated_variant_ids.npy"
)

REAL_MATRIX = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "feature_analysis",
    "real_gan_subset.npz"
)

REAL_FAMILY_IDS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "family_ids.npy"
)

REAL_VARIANT_IDS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "variant_ids.npy"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "conditional_quality"
)


# ============================================================
# FAMILY NAMES
# ============================================================

FAMILY_NAMES = {
    0: "BaseBridge",
    1: "DroidKungFu",
    2: "FakeInstaller",
    3: "GinMaster",
    4: "Opfake",
    5: "Plankton"
}


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

# Maximum number of real/generated samples used for
# pairwise comparisons inside a condition.
MAX_PAIRWISE_SAMPLES = 100

# Number of nearest-real comparisons.
MAX_NEAREST_COMPARISONS = 100


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    print(f"Found: {path}")


def binary_jaccard(a, b):
    """
    Jaccard similarity for binary feature vectors.
    """
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()

    if union == 0:
        return 1.0

    return intersection / union


def binary_cosine(a, b):
    """
    Cosine similarity for binary vectors.
    """
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return 0.0

    return np.dot(a, b) / (na * nb)


def feature_count(x):
    return np.sum(x, axis=1)


def unique_count(x):
    if len(x) == 0:
        return 0

    return np.unique(x, axis=0).shape[0]


def duplicate_percentage(x):
    if len(x) == 0:
        return 0.0

    u = unique_count(x)

    return 100.0 * (1.0 - u / len(x))


def largest_mode(x):
    if len(x) == 0:
        return 0

    _, counts = np.unique(x, axis=0, return_counts=True)

    return int(np.max(counts))


def entropy_binary(x):
    """
    Average Bernoulli entropy across features.

    Entropy is normalized by ln(2), giving a range approximately
    between 0 and 1.
    """

    if len(x) == 0:
        return 0.0

    p = np.mean(x, axis=0)

    eps = 1e-12

    h = (
        -p * np.log2(p + eps)
        -(1.0 - p) * np.log2(1.0 - p + eps)
    )

    return float(np.mean(h))


def sample_rows(x, maximum, rng):
    if len(x) <= maximum:
        return x

    idx = rng.choice(
        len(x),
        size=maximum,
        replace=False
    )

    return x[idx]


def nearest_real_metrics(generated, real, rng):
    """
    For each generated sample, compare it against real samples
    and find the nearest real sample using Jaccard distance.

    Returns mean/median/min/max nearest-real Jaccard,
    cosine and Hamming distance.
    """

    if len(generated) == 0 or len(real) == 0:
        return {
            "nearest_real_jaccard_mean": np.nan,
            "nearest_real_jaccard_median": np.nan,
            "nearest_real_jaccard_min": np.nan,
            "nearest_real_jaccard_max": np.nan,
            "nearest_real_cosine_mean": np.nan,
            "nearest_real_hamming_mean": np.nan
        }

    g = sample_rows(
        generated,
        MAX_NEAREST_COMPARISONS,
        rng
    )

    r = sample_rows(
        real,
        MAX_PAIRWISE_SAMPLES,
        rng
    )

    # Jaccard distance
    jdist = pairwise_distances(
        g.astype(bool),
        r.astype(bool),
        metric="jaccard"
    )

    nearest_jaccard = 1.0 - np.min(jdist, axis=1)

    # Cosine similarity
    cdist = pairwise_distances(
        g.astype(float),
        r.astype(float),
        metric="cosine"
    )

    nearest_cosine = 1.0 - np.min(cdist, axis=1)

    # Hamming distance
    hdist = pairwise_distances(
        g.astype(bool),
        r.astype(bool),
        metric="hamming"
    )

    # Convert fraction to number of differing features
    nearest_hamming = (
        np.min(hdist, axis=1) * g.shape[1]
    )

    return {
        "nearest_real_jaccard_mean":
            float(np.mean(nearest_jaccard)),

        "nearest_real_jaccard_median":
            float(np.median(nearest_jaccard)),

        "nearest_real_jaccard_min":
            float(np.min(nearest_jaccard)),

        "nearest_real_jaccard_max":
            float(np.max(nearest_jaccard)),

        "nearest_real_cosine_mean":
            float(np.mean(nearest_cosine)),

        "nearest_real_hamming_mean":
            float(np.mean(nearest_hamming))
    }


def pairwise_jaccard_mean(x, rng, maximum=100):
    """
    Mean Jaccard similarity between randomly sampled pairs.
    Higher = less diversity.
    """

    if len(x) < 2:
        return np.nan

    x = sample_rows(x, maximum, rng)

    if len(x) < 2:
        return np.nan

    d = pairwise_distances(
        x.astype(bool),
        metric="jaccard"
    )

    n = len(x)

    values = []

    for i in range(n):
        for j in range(i + 1, n):
            values.append(1.0 - d[i, j])

    if not values:
        return np.nan

    return float(np.mean(values))


# ============================================================
# MAIN
# ============================================================

def main():

    rng = np.random.default_rng(RANDOM_SEED)

    section("CONDITIONAL GAN QUALITY ANALYSIS")

    section("CHECKING FILES")

    files = [
        GENERATED_FEATURES,
        GENERATED_FAMILY_IDS,
        GENERATED_VARIANT_IDS,
        REAL_MATRIX,
        REAL_FAMILY_IDS,
        REAL_VARIANT_IDS
    ]

    for f in files:
        check_file(f)

    # --------------------------------------------------------
    # LOAD GENERATED
    # --------------------------------------------------------

    section("LOADING GENERATED DATA")

    generated = np.load(GENERATED_FEATURES)

    generated_family = np.load(
        GENERATED_FAMILY_IDS
    )

    generated_variant = np.load(
        GENERATED_VARIANT_IDS
    )

    print(f"Generated shape : {generated.shape}")
    print(f"Generated dtype : {generated.dtype}")
    print(f"Family shape    : {generated_family.shape}")
    print(f"Variant shape   : {generated_variant.shape}")

    # Ensure binary
    generated = (generated > 0).astype(np.uint8)

    # --------------------------------------------------------
    # LOAD REAL
    # --------------------------------------------------------

    section("LOADING REAL DATA")

    real = load_npz(REAL_MATRIX)

    if hasattr(real, "toarray"):
        real = real.toarray()

    real = (real > 0).astype(np.uint8)

    full_family = np.load(
        REAL_FAMILY_IDS
    )

    full_variant = np.load(
        REAL_VARIANT_IDS
    )

    print(f"Real shape      : {real.shape}")
    print(f"Real dtype      : {real.dtype}")
    print(f"Family IDs      : {full_family.shape}")
    print(f"Variant IDs     : {full_variant.shape}")

    # --------------------------------------------------------
    # REAL METADATA ALIGNMENT
    # --------------------------------------------------------

    section("ALIGNING REAL METADATA")

    if len(full_family) == len(real):
        real_family = full_family
        real_variant = full_variant

    else:

        print(
            "Full metadata does not match real subset."
        )

        print(
            "Attempting to use first matching metadata rows."
        )

        if len(full_family) < len(real):
            raise RuntimeError(
                "Not enough family metadata for real matrix."
            )

        real_family = full_family[:len(real)]
        real_variant = full_variant[:len(real)]

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    section("VALIDATING DATA")

    if len(generated) != len(generated_family):
        raise RuntimeError(
            "Generated feature/family alignment failed."
        )

    if len(generated) != len(generated_variant):
        raise RuntimeError(
            "Generated feature/variant alignment failed."
        )

    if len(real) != len(real_family):
        raise RuntimeError(
            "Real feature/family alignment failed."
        )

    if len(real) != len(real_variant):
        raise RuntimeError(
            "Real feature/variant alignment failed."
        )

    if generated.shape[1] != real.shape[1]:
        raise RuntimeError(
            "Generated and real feature dimensions differ."
        )

    print("Generated alignment : OK")
    print("Real alignment      : OK")
    print("Feature dimensions  : OK")

    # --------------------------------------------------------
    # GLOBAL STATISTICS
    # --------------------------------------------------------

    section("GLOBAL STATISTICS")

    gen_counts = feature_count(generated)
    real_counts = feature_count(real)

    print(
        f"Real mean feature count      : "
        f"{np.mean(real_counts):.2f}"
    )

    print(
        f"Generated mean feature count : "
        f"{np.mean(gen_counts):.2f}"
    )

    print(
        f"Real median feature count    : "
        f"{np.median(real_counts):.2f}"
    )

    print(
        f"Generated median feature count: "
        f"{np.median(gen_counts):.2f}"
    )

    print(
        f"Real unique vectors           : "
        f"{unique_count(real)}"
    )

    print(
        f"Generated unique vectors      : "
        f"{unique_count(generated)}"
    )

    # --------------------------------------------------------
    # CONDITION ANALYSIS
    # --------------------------------------------------------

    section("ANALYZING FAMILY / VARIANT CONDITIONS")

    conditions = sorted(
        set(
            zip(
                generated_family.tolist(),
                generated_variant.tolist()
            )
        )
    )

    print(
        f"Unique generated conditions: "
        f"{len(conditions)}"
    )

    results = []

    for idx, (family_id, variant_id) in enumerate(
        conditions,
        start=1
    ):

        gen_mask = (
            (generated_family == family_id)
            &
            (generated_variant == variant_id)
        )

        real_mask = (
            (real_family == family_id)
            &
            (real_variant == variant_id)
        )

        g = generated[gen_mask]
        r = real[real_mask]

        if len(g) == 0:
            continue

        family_name = FAMILY_NAMES.get(
            int(family_id),
            f"Family_{family_id}"
        )

        # Basic statistics
        g_counts = feature_count(g)

        r_counts = feature_count(r)

        g_unique = unique_count(g)
        g_dup = duplicate_percentage(g)
        g_mode = largest_mode(g)

        g_mode_pct = (
            100.0 * g_mode / len(g)
            if len(g) > 0 else 0.0
        )

        g_entropy = entropy_binary(g)

        r_entropy = entropy_binary(r)

        g_pair_jaccard = pairwise_jaccard_mean(
            g,
            rng
        )

        # Feature frequency correlation
        if len(r) > 0:

            gf = np.mean(g, axis=0)
            rf = np.mean(r, axis=0)

            if (
                np.std(gf) > 0
                and
                np.std(rf) > 0
            ):

                frequency_corr = float(
                    np.corrcoef(
                        gf,
                        rf
                    )[0, 1]
                )

            else:
                frequency_corr = np.nan

            mean_freq_difference = float(
                np.mean(np.abs(gf - rf))
            )

        else:
            frequency_corr = np.nan
            mean_freq_difference = np.nan

        # Nearest real
        nearest = nearest_real_metrics(
            g,
            r,
            rng
        )

        # Feature vocabulary overlap
        generated_features = np.where(
            np.sum(g, axis=0) > 0
        )[0]

        if len(r) > 0:

            real_features = np.where(
                np.sum(r, axis=0) > 0
            )[0]

            generated_feature_set = set(
                generated_features.tolist()
            )

            real_feature_set = set(
                real_features.tolist()
            )

            intersection = (
                generated_feature_set
                &
                real_feature_set
            )

            union = (
                generated_feature_set
                |
                real_feature_set
            )

            if len(union) > 0:
                feature_jaccard = (
                    len(intersection)
                    /
                    len(union)
                )
            else:
                feature_jaccard = 1.0

            real_coverage = (
                len(intersection)
                /
                len(real_feature_set)
                if len(real_feature_set) > 0
                else 0.0
            )

        else:

            feature_jaccard = np.nan
            real_coverage = np.nan

        result = {
            "family_id":
                int(family_id),

            "family_name":
                family_name,

            "variant_id":
                int(variant_id),

            "real_samples":
                int(len(r)),

            "generated_samples":
                int(len(g)),

            "real_mean_features":
                float(np.mean(r_counts))
                if len(r) else np.nan,

            "generated_mean_features":
                float(np.mean(g_counts)),

            "mean_feature_difference":
                float(
                    np.mean(g_counts)
                    -
                    np.mean(r_counts)
                )
                if len(r)
                else np.nan,

            "real_median_features":
                float(np.median(r_counts))
                if len(r) else np.nan,

            "generated_median_features":
                float(np.median(g_counts)),

            "generated_unique":
                int(g_unique),

            "generated_duplicate_percentage":
                float(g_dup),

            "generated_largest_mode":
                int(g_mode),

            "generated_largest_mode_percentage":
                float(g_mode_pct),

            "generated_entropy":
                float(g_entropy),

            "real_entropy":
                float(r_entropy),

            "generated_pair_jaccard_mean":
                float(g_pair_jaccard),

            "feature_frequency_correlation":
                frequency_corr,

            "mean_feature_frequency_difference":
                mean_freq_difference,

            "feature_vocabulary_jaccard":
                feature_jaccard,

            "real_feature_coverage":
                real_coverage,

            **nearest
        }

        results.append(result)

        print(
            f"[{idx:2d}/{len(conditions)}] "
            f"{family_name:<15} "
            f"Variant {int(variant_id):2d} | "
            f"Real {len(r):4d} | "
            f"Gen {len(g):3d} | "
            f"Unique {g_unique:3d} | "
            f"Dup {g_dup:6.2f}% | "
            f"Jaccard "
            f"{nearest['nearest_real_jaccard_mean']:.3f}"
        )

    df = pd.DataFrame(results)

    # --------------------------------------------------------
    # QUALITY SCORE
    # --------------------------------------------------------

    section("CALCULATING CONDITIONAL QUALITY SCORE")

    """
    The score is not a machine-learning accuracy metric.

    It is a ranking score designed to identify conditions
    that simultaneously have:

      1. reasonable generated diversity
      2. low duplication
      3. good similarity to real samples
      4. good feature-frequency agreement
      5. reasonable feature-count agreement
    """

    scores = []

    for _, row in df.iterrows():

        score = 0.0
        weight_total = 0.0

        # ----------------------------------------------------
        # Diversity
        # ----------------------------------------------------

        diversity = (
            row["generated_unique"]
            /
            row["generated_samples"]
        )

        diversity = np.clip(
            diversity,
            0.0,
            1.0
        )

        score += 0.25 * diversity
        weight_total += 0.25

        # ----------------------------------------------------
        # Nearest-real Jaccard
        # ----------------------------------------------------

        j = row[
            "nearest_real_jaccard_mean"
        ]

        if np.isfinite(j):

            score += 0.25 * np.clip(
                j,
                0.0,
                1.0
            )

            weight_total += 0.25

        # ----------------------------------------------------
        # Cosine similarity
        # ----------------------------------------------------

        c = row[
            "nearest_real_cosine_mean"
        ]

        if np.isfinite(c):

            score += 0.15 * np.clip(
                c,
                0.0,
                1.0
            )

            weight_total += 0.15

        # ----------------------------------------------------
        # Feature-frequency correlation
        # ----------------------------------------------------

        corr = row[
            "feature_frequency_correlation"
        ]

        if np.isfinite(corr):

            corr_score = (
                corr + 1.0
            ) / 2.0

            score += 0.15 * corr_score
            weight_total += 0.15

        # ----------------------------------------------------
        # Feature-count agreement
        # ----------------------------------------------------

        real_mean = row[
            "real_mean_features"
        ]

        gen_mean = row[
            "generated_mean_features"
        ]

        if (
            np.isfinite(real_mean)
            and
            real_mean > 0
        ):

            count_error = abs(
                gen_mean - real_mean
            ) / real_mean

            count_score = np.exp(
                -count_error
            )

            score += 0.20 * count_score
            weight_total += 0.20

        if weight_total > 0:
            final_score = score / weight_total
        else:
            final_score = np.nan

        scores.append(final_score)

    df[
        "conditional_quality_score"
    ] = scores

    # --------------------------------------------------------
    # DIAGNOSIS
    # --------------------------------------------------------

    def diagnosis(row):

        dup = row[
            "generated_duplicate_percentage"
        ]

        mode = row[
            "generated_largest_mode_percentage"
        ]

        jaccard = row[
            "nearest_real_jaccard_mean"
        ]

        diversity = (
            row["generated_unique"]
            /
            row["generated_samples"]
        )

        if (
            mode >= 80
            or
            diversity < 0.05
        ):
            return "SEVERE COLLAPSE"

        if (
            dup >= 80
            or
            diversity < 0.20
        ):
            return "HIGH COLLAPSE"

        if (
            dup >= 60
            or
            diversity < 0.40
        ):
            return "MODERATE COLLAPSE"

        if (
            np.isfinite(jaccard)
            and
            jaccard >= 0.50
        ):
            return "GOOD"

        return "LOW QUALITY"

    df["diagnosis"] = df.apply(
        diagnosis,
        axis=1
    )

    # --------------------------------------------------------
    # MOST COLLAPSED
    # --------------------------------------------------------

    section("MOST COLLAPSED CONDITIONS")

    collapsed = df.sort_values(
        [
            "generated_duplicate_percentage",
            "generated_largest_mode_percentage"
        ],
        ascending=False
    )

    display_columns = [
        "family_id",
        "family_name",
        "variant_id",
        "real_samples",
        "generated_unique",
        "generated_duplicate_percentage",
        "generated_largest_mode_percentage",
        "nearest_real_jaccard_mean",
        "nearest_real_cosine_mean",
        "conditional_quality_score",
        "diagnosis"
    ]

    print(
        collapsed[
            display_columns
        ].head(20).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # BEST CONDITIONS
    # --------------------------------------------------------

    section("BEST CONDITIONS")

    best = df.sort_values(
        "conditional_quality_score",
        ascending=False
    )

    print(
        best[
            display_columns
        ].head(20).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # WORST QUALITY
    # --------------------------------------------------------

    section("LOWEST QUALITY CONDITIONS")

    worst = df.sort_values(
        "conditional_quality_score",
        ascending=True
    )

    print(
        worst[
            display_columns
        ].head(20).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # FAMILY SUMMARY
    # --------------------------------------------------------

    section("FAMILY-LEVEL SUMMARY")

    family_rows = []

    for family_id in sorted(
        df["family_id"].unique()
    ):

        subset = df[
            df["family_id"] == family_id
        ]

        family_name = FAMILY_NAMES.get(
            int(family_id),
            f"Family_{family_id}"
        )

        family_rows.append({

            "family_id":
                int(family_id),

            "family_name":
                family_name,

            "variants":
                len(subset),

            "real_samples":
                int(
                    subset["real_samples"].sum()
                ),

            "generated_samples":
                int(
                    subset["generated_samples"].sum()
                ),

            "mean_generated_unique_ratio":
                float(
                    np.mean(
                        subset["generated_unique"]
                        /
                        subset["generated_samples"]
                    )
                ),

            "mean_duplicate_percentage":
                float(
                    np.mean(
                        subset[
                            "generated_duplicate_percentage"
                        ]
                    )
                ),

            "mean_largest_mode_percentage":
                float(
                    np.mean(
                        subset[
                            "generated_largest_mode_percentage"
                        ]
                    )
                ),

            "mean_nearest_real_jaccard":
                float(
                    subset[
                        "nearest_real_jaccard_mean"
                    ].mean()
                ),

            "mean_nearest_real_cosine":
                float(
                    subset[
                        "nearest_real_cosine_mean"
                    ].mean()
                ),

            "mean_frequency_correlation":
                float(
                    subset[
                        "feature_frequency_correlation"
                    ].mean()
                ),

            "mean_quality_score":
                float(
                    subset[
                        "conditional_quality_score"
                    ].mean()
                )
        })

    family_df = pd.DataFrame(
        family_rows
    )

    print(
        family_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # QUALITY COUNTS
    # --------------------------------------------------------

    section("DIAGNOSIS COUNTS")

    print(
        df["diagnosis"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    section("SAVING RESULTS")

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    all_results = os.path.join(
        OUTPUT_DIR,
        "conditional_quality.csv"
    )

    family_results = os.path.join(
        OUTPUT_DIR,
        "family_conditional_quality.csv"
    )

    collapsed_results = os.path.join(
        OUTPUT_DIR,
        "most_collapsed_conditions.csv"
    )

    best_results = os.path.join(
        OUTPUT_DIR,
        "best_conditions.csv"
    )

    worst_results = os.path.join(
        OUTPUT_DIR,
        "lowest_quality_conditions.csv"
    )

    df.to_csv(
        all_results,
        index=False
    )

    family_df.to_csv(
        family_results,
        index=False
    )

    collapsed.head(20).to_csv(
        collapsed_results,
        index=False
    )

    best.head(20).to_csv(
        best_results,
        index=False
    )

    worst.head(20).to_csv(
        worst_results,
        index=False
    )

    print(f"Saved: {all_results}")
    print(f"Saved: {family_results}")
    print(f"Saved: {collapsed_results}")
    print(f"Saved: {best_results}")
    print(f"Saved: {worst_results}")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    section("FINAL SUMMARY")

    print(
        f"Conditions analyzed        : {len(df)}"
    )

    print(
        f"Mean quality score          : "
        f"{df['conditional_quality_score'].mean():.4f}"
    )

    print(
        f"Mean generated unique ratio : "
        f"{np.mean(df['generated_unique'] / df['generated_samples']):.4f}"
    )

    print(
        f"Mean duplicate percentage   : "
        f"{df['generated_duplicate_percentage'].mean():.2f}%"
    )

    print(
        f"Mean nearest-real Jaccard   : "
        f"{df['nearest_real_jaccard_mean'].mean():.4f}"
    )

    print(
        f"Mean nearest-real cosine    : "
        f"{df['nearest_real_cosine_mean'].mean():.4f}"
    )

    print()
    print("Diagnosis distribution:")

    for name, count in (
        df["diagnosis"]
        .value_counts()
        .items()
    ):
        print(
            f"  {name:<20}: {count}"
        )

    print()
    print("Output directory:")
    print(OUTPUT_DIR)

    section("DONE")


if __name__ == "__main__":
    main()