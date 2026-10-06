import os
import numpy as np
import pandas as pd
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

GENERATED_FEATURES = os.path.join(
    BASE_DIR,
    r"gan_dataset\cgan\evaluation\threshold_analysis\generated_features_best_threshold.npy"
)

GENERATED_FAMILIES = os.path.join(
    BASE_DIR,
    r"gan_dataset\cgan\evaluation\generated_family_ids.npy"
)

GENERATED_VARIANTS = os.path.join(
    BASE_DIR,
    r"gan_dataset\cgan\evaluation\generated_variant_ids.npy"
)

REAL_FEATURES = os.path.join(
    BASE_DIR,
    r"gan_dataset\cgan\evaluation\feature_analysis\real_gan_subset.npz"
)

REAL_FAMILIES = os.path.join(
    BASE_DIR,
    r"gan_dataset\family_ids.npy"
)

REAL_VARIANTS = os.path.join(
    BASE_DIR,
    r"gan_dataset\variant_ids.npy"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    r"gan_dataset\cgan\evaluation\mode_collapse"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# FAMILY NAMES
# ============================================================

FAMILY_NAMES = {
    0: "BaseBridge",
    1: "DroidKungFu",
    2: "FakeInstaller",
    3: "GinMaster",
    4: "Opfake",
    5: "Plankton",
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_file(path, description):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )

    print(f"Found: {path}")


def load_sparse_or_dense(path):
    """
    Loads either:
      - .npy dense matrix
      - .npz sparse SciPy matrix
    """

    if path.endswith(".npy"):
        return np.load(path)

    if path.endswith(".npz"):
        data = np.load(path)

        # SciPy sparse NPZ
        if all(
            key in data.files
            for key in ["indices", "indptr", "shape", "data"]
        ):
            from scipy.sparse import load_npz
            return load_npz(path)

        # Dense NPZ fallback
        for key in data.files:
            arr = data[key]

            if isinstance(arr, np.ndarray) and arr.ndim == 2:
                return arr

        raise RuntimeError(
            f"Could not determine matrix format inside:\n{path}"
        )

    raise RuntimeError(f"Unsupported file format: {path}")


def to_dense_uint8(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    matrix = np.asarray(matrix)

    # Ensure binary representation
    matrix = (matrix > 0).astype(np.uint8)

    return matrix


def pairwise_jaccard_sample(X, sample_size=5000, seed=42):
    """
    Calculates random pairwise Jaccard similarity.

    This avoids constructing a massive NxN matrix.
    """

    n = len(X)

    if n < 2:
        return np.array([])

    rng = np.random.default_rng(seed)

    pair_count = min(sample_size, n * (n - 1) // 2)

    values = []

    for _ in range(pair_count):

        i, j = rng.choice(n, size=2, replace=False)

        a = X[i]
        b = X[j]

        intersection = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()

        if union == 0:
            score = 1.0
        else:
            score = intersection / union

        values.append(score)

    return np.asarray(values, dtype=np.float64)


def unique_count(X):
    """
    Number of unique binary feature vectors.
    """

    if len(X) == 0:
        return 0

    return np.unique(X, axis=0).shape[0]


def duplicate_statistics(X):

    n = len(X)

    if n == 0:
        return {
            "samples": 0,
            "unique": 0,
            "duplicates": 0,
            "duplicate_percentage": 0.0,
            "largest_mode": 0,
            "largest_mode_percentage": 0.0,
        }

    _, counts = np.unique(
        X,
        axis=0,
        return_counts=True
    )

    unique = len(counts)

    duplicates = n - unique

    largest_mode = int(counts.max())

    duplicate_percentage = (
        duplicates / n * 100.0
    )

    largest_mode_percentage = (
        largest_mode / n * 100.0
    )

    return {
        "samples": n,
        "unique": unique,
        "duplicates": duplicates,
        "duplicate_percentage": duplicate_percentage,
        "largest_mode": largest_mode,
        "largest_mode_percentage": largest_mode_percentage,
    }


def feature_entropy(X):
    """
    Average binary entropy across features.

    Higher entropy means a feature varies more across samples.
    """

    if len(X) == 0:
        return 0.0

    probabilities = X.mean(axis=0)

    eps = 1e-12

    entropy = -(
        probabilities * np.log2(probabilities + eps)
        +
        (1 - probabilities)
        * np.log2(1 - probabilities + eps)
    )

    return float(np.mean(entropy))


def feature_frequency_stats(X):

    frequencies = X.mean(axis=0)

    return {
        "mean": float(np.mean(frequencies)),
        "std": float(np.std(frequencies)),
        "min": float(np.min(frequencies)),
        "max": float(np.max(frequencies)),
        "features_used": int(np.sum(frequencies > 0)),
    }


# ============================================================
# START
# ============================================================

print("=" * 70)
print("GAN MODE COLLAPSE ANALYSIS")
print("=" * 70)

# ============================================================
# CHECK FILES
# ============================================================

section("CHECKING FILES")

check_file(
    GENERATED_FEATURES,
    "Generated feature matrix"
)

check_file(
    GENERATED_FAMILIES,
    "Generated family IDs"
)

check_file(
    GENERATED_VARIANTS,
    "Generated variant IDs"
)

check_file(
    REAL_FEATURES,
    "Real feature matrix"
)

check_file(
    REAL_FAMILIES,
    "Real family IDs"
)

check_file(
    REAL_VARIANTS,
    "Real variant IDs"
)

# ============================================================
# LOAD GENERATED DATA
# ============================================================

section("LOADING GENERATED DATA")

generated = np.load(GENERATED_FEATURES)

generated_families = np.load(
    GENERATED_FAMILIES
)

generated_variants = np.load(
    GENERATED_VARIANTS
)

generated = to_dense_uint8(generated)

print(f"Generated shape : {generated.shape}")
print(f"Family shape    : {generated_families.shape}")
print(f"Variant shape   : {generated_variants.shape}")

# ============================================================
# LOAD REAL DATA
# ============================================================

section("LOADING REAL DATA")

real = load_sparse_or_dense(
    REAL_FEATURES
)

real = to_dense_uint8(real)

real_families = np.load(
    REAL_FAMILIES
)

real_variants = np.load(
    REAL_VARIANTS
)

print(f"Real shape      : {real.shape}")
print(f"Family shape    : {real_families.shape}")
print(f"Variant shape   : {real_variants.shape}")

# ============================================================
# VALIDATION
# ============================================================

section("VALIDATING DATA")

if generated.shape[0] != len(generated_families):
    raise RuntimeError(
        "Generated feature rows do not match generated family IDs."
    )

if generated.shape[0] != len(generated_variants):
    raise RuntimeError(
        "Generated feature rows do not match generated variant IDs."
    )

if real.shape[0] != len(real_families):
    raise RuntimeError(
        "Real feature rows do not match real family IDs."
    )

if real.shape[0] != len(real_variants):
    raise RuntimeError(
        "Real feature rows do not match real variant IDs."
    )

if generated.shape[1] != real.shape[1]:
    raise RuntimeError(
        "Real and generated feature dimensions do not match."
    )

print("Generated alignment : OK")
print("Real alignment      : OK")
print("Feature dimensions  : OK")

# ============================================================
# GLOBAL MODE COLLAPSE
# ============================================================

section("GLOBAL MODE COLLAPSE")

generated_dup = duplicate_statistics(
    generated
)

real_dup = duplicate_statistics(
    real
)

print("GENERATED")
print(f"Samples              : {generated_dup['samples']}")
print(f"Unique vectors       : {generated_dup['unique']}")
print(f"Exact duplicates     : {generated_dup['duplicates']}")
print(
    f"Duplicate percentage : "
    f"{generated_dup['duplicate_percentage']:.2f}%"
)
print(
    f"Largest mode         : "
    f"{generated_dup['largest_mode']}"
)
print(
    f"Largest mode %       : "
    f"{generated_dup['largest_mode_percentage']:.2f}%"
)

print("\nREAL")
print(f"Samples              : {real_dup['samples']}")
print(f"Unique vectors       : {real_dup['unique']}")
print(f"Exact duplicates     : {real_dup['duplicates']}")
print(
    f"Duplicate percentage : "
    f"{real_dup['duplicate_percentage']:.2f}%"
)

# ============================================================
# GLOBAL FEATURE ENTROPY
# ============================================================

section("GLOBAL FEATURE ENTROPY")

generated_entropy = feature_entropy(
    generated
)

real_entropy = feature_entropy(
    real
)

print(
    f"Real average feature entropy      : "
    f"{real_entropy:.6f}"
)

print(
    f"Generated average feature entropy : "
    f"{generated_entropy:.6f}"
)

print(
    f"Entropy difference                : "
    f"{generated_entropy - real_entropy:.6f}"
)

# ============================================================
# GLOBAL PAIRWISE DIVERSITY
# ============================================================

section("GLOBAL GENERATED DIVERSITY")

pair_jaccard = pairwise_jaccard_sample(
    generated,
    sample_size=5000
)

if len(pair_jaccard) > 0:

    print(f"Pairs analyzed       : {len(pair_jaccard)}")
    print(
        f"Mean pair Jaccard    : "
        f"{np.mean(pair_jaccard):.6f}"
    )
    print(
        f"Median pair Jaccard  : "
        f"{np.median(pair_jaccard):.6f}"
    )
    print(
        f"Minimum pair Jaccard : "
        f"{np.min(pair_jaccard):.6f}"
    )
    print(
        f"Maximum pair Jaccard : "
        f"{np.max(pair_jaccard):.6f}"
    )

# ============================================================
# FAMILY-LEVEL ANALYSIS
# ============================================================

section("FAMILY-LEVEL MODE COLLAPSE")

family_rows = []

for family_id in sorted(
    np.unique(generated_families)
):

    gen_mask = (
        generated_families == family_id
    )

    real_mask = (
        real_families == family_id
    )

    gen_X = generated[gen_mask]
    real_X = real[real_mask]

    gen_stats = duplicate_statistics(
        gen_X
    )

    real_stats = duplicate_statistics(
        real_X
    )

    gen_entropy = feature_entropy(
        gen_X
    )

    real_entropy_family = feature_entropy(
        real_X
    )

    pairs = pairwise_jaccard_sample(
        gen_X,
        sample_size=1000
    )

    if len(pairs) > 0:
        pair_mean = float(np.mean(pairs))
        pair_median = float(np.median(pairs))
    else:
        pair_mean = np.nan
        pair_median = np.nan

    name = FAMILY_NAMES.get(
        int(family_id),
        f"Family_{family_id}"
    )

    print(
        f"\nFamily {family_id} ({name})"
    )

    print(
        f"  Generated samples      : "
        f"{len(gen_X)}"
    )

    print(
        f"  Generated unique       : "
        f"{gen_stats['unique']}"
    )

    print(
        f"  Generated duplicates   : "
        f"{gen_stats['duplicate_percentage']:.2f}%"
    )

    print(
        f"  Largest generated mode : "
        f"{gen_stats['largest_mode']}"
    )

    print(
        f"  Largest mode %         : "
        f"{gen_stats['largest_mode_percentage']:.2f}%"
    )

    print(
        f"  Generated entropy      : "
        f"{gen_entropy:.6f}"
    )

    print(
        f"  Real entropy           : "
        f"{real_entropy_family:.6f}"
    )

    print(
        f"  Pair Jaccard mean      : "
        f"{pair_mean:.6f}"
    )

    family_rows.append({
        "family_id": int(family_id),
        "family_name": name,

        "generated_samples": len(gen_X),
        "generated_unique": gen_stats["unique"],
        "generated_duplicates":
            gen_stats["duplicates"],

        "generated_duplicate_percentage":
            gen_stats["duplicate_percentage"],

        "generated_largest_mode":
            gen_stats["largest_mode"],

        "generated_largest_mode_percentage":
            gen_stats["largest_mode_percentage"],

        "real_samples": len(real_X),
        "real_unique": real_stats["unique"],
        "real_duplicate_percentage":
            real_stats["duplicate_percentage"],

        "generated_entropy": gen_entropy,
        "real_entropy": real_entropy_family,

        "generated_pair_jaccard_mean":
            pair_mean,

        "generated_pair_jaccard_median":
            pair_median,
    })

family_df = pd.DataFrame(
    family_rows
)

# ============================================================
# VARIANT-LEVEL ANALYSIS
# ============================================================

section("VARIANT-LEVEL MODE COLLAPSE")

variant_rows = []

all_variants = sorted(
    np.unique(generated_variants)
)

for variant_id in all_variants:

    gen_mask = (
        generated_variants == variant_id
    )

    real_mask = (
        real_variants == variant_id
    )

    gen_X = generated[gen_mask]
    real_X = real[real_mask]

    gen_stats = duplicate_statistics(
        gen_X
    )

    real_stats = duplicate_statistics(
        real_X
    )

    gen_entropy = feature_entropy(
        gen_X
    )

    real_entropy_variant = feature_entropy(
        real_X
    )

    pairs = pairwise_jaccard_sample(
        gen_X,
        sample_size=500
    )

    if len(pairs) > 0:
        pair_mean = float(np.mean(pairs))
        pair_median = float(np.median(pairs))
    else:
        pair_mean = np.nan
        pair_median = np.nan

    family_id = None

    if len(gen_X) > 0:
        family_id = int(
            generated_families[gen_mask][0]
        )

    print(
        f"Variant {variant_id:3d} | "
        f"Family {family_id} | "
        f"Samples {len(gen_X):3d} | "
        f"Unique {gen_stats['unique']:3d} | "
        f"Duplicates "
        f"{gen_stats['duplicate_percentage']:6.2f}% | "
        f"Mode "
        f"{gen_stats['largest_mode_percentage']:6.2f}%"
    )

    variant_rows.append({
        "variant_id": int(variant_id),
        "family_id": family_id,

        "generated_samples": len(gen_X),
        "generated_unique": gen_stats["unique"],

        "generated_duplicates":
            gen_stats["duplicates"],

        "generated_duplicate_percentage":
            gen_stats["duplicate_percentage"],

        "generated_largest_mode":
            gen_stats["largest_mode"],

        "generated_largest_mode_percentage":
            gen_stats["largest_mode_percentage"],

        "real_samples": len(real_X),
        "real_unique": real_stats["unique"],

        "real_duplicate_percentage":
            real_stats["duplicate_percentage"],

        "generated_entropy": gen_entropy,
        "real_entropy": real_entropy_variant,

        "generated_pair_jaccard_mean":
            pair_mean,

        "generated_pair_jaccard_median":
            pair_median,
    })

variant_df = pd.DataFrame(
    variant_rows
)

# ============================================================
# IDENTIFY WORST COLLAPSED VARIANTS
# ============================================================

section("MOST COLLAPSED VARIANTS")

worst_variants = variant_df.sort_values(
    by=[
        "generated_duplicate_percentage",
        "generated_largest_mode_percentage"
    ],
    ascending=False
)

print(
    worst_variants[
        [
            "variant_id",
            "family_id",
            "generated_samples",
            "generated_unique",
            "generated_duplicate_percentage",
            "generated_largest_mode",
            "generated_largest_mode_percentage",
            "generated_entropy",
            "generated_pair_jaccard_mean"
        ]
    ].head(20).to_string(
        index=False
    )
)

# ============================================================
# IDENTIFY HEALTHIEST VARIANTS
# ============================================================

section("MOST DIVERSE VARIANTS")

best_variants = variant_df.sort_values(
    by=[
        "generated_duplicate_percentage",
        "generated_pair_jaccard_mean"
    ],
    ascending=[
        True,
        True
    ]
)

print(
    best_variants[
        [
            "variant_id",
            "family_id",
            "generated_samples",
            "generated_unique",
            "generated_duplicate_percentage",
            "generated_largest_mode_percentage",
            "generated_entropy",
            "generated_pair_jaccard_mean"
        ]
    ].head(20).to_string(
        index=False
    )
)

# ============================================================
# FEATURE FREQUENCY COLLAPSE
# ============================================================

section("FEATURE FREQUENCY ANALYSIS")

real_freq = real.mean(axis=0)
generated_freq = generated.mean(axis=0)

frequency_difference = np.abs(
    real_freq - generated_freq
)

print(
    f"Real mean feature probability      : "
    f"{np.mean(real_freq):.6f}"
)

print(
    f"Generated mean feature probability : "
    f"{np.mean(generated_freq):.6f}"
)

print(
    f"Mean absolute frequency difference : "
    f"{np.mean(frequency_difference):.6f}"
)

print(
    f"Maximum frequency difference       : "
    f"{np.max(frequency_difference):.6f}"
)

# ============================================================
# MOST COMMON GENERATED VECTORS
# ============================================================

section("MOST COMMON GENERATED MODES")

unique_vectors, counts = np.unique(
    generated,
    axis=0,
    return_counts=True
)

order = np.argsort(
    counts
)[::-1]

top_modes = []

for rank, index in enumerate(
    order[:20],
    start=1
):

    vector = unique_vectors[index]
    count = int(counts[index])

    feature_count = int(
        vector.sum()
    )

    percentage = (
        count /
        len(generated)
        *
        100
    )

    print(
        f"Mode {rank:2d} | "
        f"Count {count:4d} | "
        f"Percentage {percentage:7.3f}% | "
        f"Features {feature_count}"
    )

    top_modes.append({
        "rank": rank,
        "count": count,
        "percentage": percentage,
        "feature_count": feature_count,
    })

top_modes_df = pd.DataFrame(
    top_modes
)

# ============================================================
# COLLAPSE SCORE
# ============================================================

section("MODE COLLAPSE SCORE")

unique_ratio = (
    generated_dup["unique"] /
    generated_dup["samples"]
)

duplicate_ratio = (
    generated_dup["duplicate_percentage"] /
    100.0
)

largest_mode_ratio = (
    generated_dup["largest_mode_percentage"] /
    100.0
)

# A simple diagnostic score:
#
# 0 = no obvious exact-duplicate collapse
# 1 = complete collapse to one vector
#
# This is a diagnostic, not a formal GAN metric.

collapse_score = (
    0.5 * duplicate_ratio
    +
    0.5 * largest_mode_ratio
)

print(
    f"Unique vector ratio : "
    f"{unique_ratio:.6f}"
)

print(
    f"Duplicate ratio     : "
    f"{duplicate_ratio:.6f}"
)

print(
    f"Largest mode ratio  : "
    f"{largest_mode_ratio:.6f}"
)

print(
    f"Collapse score      : "
    f"{collapse_score:.6f}"
)

if collapse_score >= 0.75:

    diagnosis = (
        "SEVERE MODE COLLAPSE"
    )

elif collapse_score >= 0.50:

    diagnosis = (
        "STRONG MODE COLLAPSE"
    )

elif collapse_score >= 0.25:

    diagnosis = (
        "MODERATE MODE COLLAPSE"
    )

else:

    diagnosis = (
        "LOW EXACT-DUPLICATE COLLAPSE"
    )

print(
    f"\nDiagnosis: {diagnosis}"
)

# ============================================================
# FAMILY COLLAPSE RANKING
# ============================================================

section("FAMILY COLLAPSE RANKING")

family_ranked = family_df.sort_values(
    by="generated_duplicate_percentage",
    ascending=False
)

print(
    family_ranked[
        [
            "family_id",
            "family_name",
            "generated_samples",
            "generated_unique",
            "generated_duplicate_percentage",
            "generated_largest_mode_percentage",
            "generated_entropy",
            "generated_pair_jaccard_mean"
        ]
    ].to_string(
        index=False
    )
)

# ============================================================
# SAVE RESULTS
# ============================================================

section("SAVING RESULTS")

global_summary = pd.DataFrame([
    {
        "generated_samples":
            generated_dup["samples"],

        "generated_unique_vectors":
            generated_dup["unique"],

        "generated_duplicates":
            generated_dup["duplicates"],

        "generated_duplicate_percentage":
            generated_dup[
                "duplicate_percentage"
            ],

        "largest_mode":
            generated_dup[
                "largest_mode"
            ],

        "largest_mode_percentage":
            generated_dup[
                "largest_mode_percentage"
            ],

        "real_unique_vectors":
            real_dup["unique"],

        "real_duplicate_percentage":
            real_dup[
                "duplicate_percentage"
            ],

        "real_feature_entropy":
            real_entropy,

        "generated_feature_entropy":
            generated_entropy,

        "entropy_difference":
            generated_entropy -
            real_entropy,

        "mean_pair_jaccard":
            float(np.mean(pair_jaccard))
            if len(pair_jaccard) > 0
            else np.nan,

        "median_pair_jaccard":
            float(np.median(pair_jaccard))
            if len(pair_jaccard) > 0
            else np.nan,

        "unique_vector_ratio":
            unique_ratio,

        "collapse_score":
            collapse_score,

        "diagnosis":
            diagnosis,
    }
])

global_path = os.path.join(
    OUTPUT_DIR,
    "mode_collapse_summary.csv"
)

family_path = os.path.join(
    OUTPUT_DIR,
    "family_mode_collapse.csv"
)

variant_path = os.path.join(
    OUTPUT_DIR,
    "variant_mode_collapse.csv"
)

modes_path = os.path.join(
    OUTPUT_DIR,
    "top_generated_modes.csv"
)

frequency_path = os.path.join(
    OUTPUT_DIR,
    "feature_frequency_difference.csv"
)

global_summary.to_csv(
    global_path,
    index=False
)

family_df.to_csv(
    family_path,
    index=False
)

variant_df.to_csv(
    variant_path,
    index=False
)

top_modes_df.to_csv(
    modes_path,
    index=False
)

frequency_df = pd.DataFrame({
    "feature_index":
        np.arange(generated.shape[1]),

    "real_frequency":
        real_freq,

    "generated_frequency":
        generated_freq,

    "absolute_difference":
        frequency_difference,
})

frequency_df.to_csv(
    frequency_path,
    index=False
)

print(f"Saved: {global_path}")
print(f"Saved: {family_path}")
print(f"Saved: {variant_path}")
print(f"Saved: {modes_path}")
print(f"Saved: {frequency_path}")

# ============================================================
# FINAL SUMMARY
# ============================================================

section("FINAL SUMMARY")

print(
    f"Generated samples          : "
    f"{generated.shape[0]}"
)

print(
    f"Unique generated vectors   : "
    f"{generated_dup['unique']}"
)

print(
    f"Exact duplicate percentage : "
    f"{generated_dup['duplicate_percentage']:.2f}%"
)

print(
    f"Largest mode               : "
    f"{generated_dup['largest_mode']}"
)

print(
    f"Largest mode percentage    : "
    f"{generated_dup['largest_mode_percentage']:.2f}%"
)

print(
    f"Real entropy               : "
    f"{real_entropy:.6f}"
)

print(
    f"Generated entropy          : "
    f"{generated_entropy:.6f}"
)

print(
    f"Mean pair Jaccard          : "
    f"{np.mean(pair_jaccard):.6f}"
)

print(
    f"Collapse score             : "
    f"{collapse_score:.6f}"
)

print(
    f"Diagnosis                  : "
    f"{diagnosis}"
)

print(
    "\nOutput directory:"
)

print(OUTPUT_DIR)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)