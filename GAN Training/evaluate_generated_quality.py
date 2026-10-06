import os
import numpy as np
import pandas as pd
from scipy import sparse
from collections import defaultdict

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

REAL_MATRIX = os.path.join(
    BASE_DIR, "drebin_matrix.npz"
)

GENERATED_FEATURES = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "threshold_analysis",
    "generated_features_best_threshold.npy"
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

LATENT_METADATA = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "latent_metadata.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "quality_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required file not found:\n{path}")
    print(f"Found: {path}")


def feature_counts(matrix):
    return np.sum(matrix > 0, axis=1).astype(np.int64)


def safe_jaccard(a, b):
    """
    Jaccard similarity between two binary feature vectors.
    """
    a = a.astype(bool)
    b = b.astype(bool)

    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def cosine_similarity(a, b):
    """
    Cosine similarity between two binary vectors.
    """
    a = a.astype(np.float32)
    b = b.astype(np.float32)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return 0.0

    return float(np.dot(a, b) / (na * nb))


def hamming_distance(a, b):
    """
    Number of differing binary features.
    """
    return int(np.sum(a != b))


def nearest_real_metrics(generated, real):
    """
    For each generated vector, find its nearest real vector
    using Jaccard similarity.

    Returns:
        nearest_jaccard
        nearest_cosine
        nearest_hamming
    """

    n_generated = generated.shape[0]

    nearest_jaccard = np.zeros(n_generated, dtype=np.float32)
    nearest_cosine = np.zeros(n_generated, dtype=np.float32)
    nearest_hamming = np.zeros(n_generated, dtype=np.int32)

    print(f"Comparing {n_generated} generated samples against {real.shape[0]} real samples...")

    for i in range(n_generated):

        g = generated[i]

        best_j = -1.0
        best_c = 0.0
        best_h = real.shape[1]

        for j in range(real.shape[0]):

            r = real[j]

            intersection = np.logical_and(g, r).sum()
            union = np.logical_or(g, r).sum()

            if union == 0:
                jac = 1.0
            else:
                jac = intersection / union

            if jac > best_j:
                best_j = jac
                best_c = cosine_similarity(g, r)
                best_h = hamming_distance(g, r)

        nearest_jaccard[i] = best_j
        nearest_cosine[i] = best_c
        nearest_hamming[i] = best_h

        if (i + 1) % 100 == 0 or i + 1 == n_generated:
            print(
                f"Processed {i + 1:5d} / {n_generated}"
            )

    return (
        nearest_jaccard,
        nearest_cosine,
        nearest_hamming
    )


# ============================================================
# START
# ============================================================

print("=" * 70)
print("GENERATED DREBIN FEATURE QUALITY EVALUATION")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

section("CHECKING FILES")

check_file(REAL_MATRIX)
check_file(GENERATED_FEATURES)
check_file(REAL_FAMILY_IDS)
check_file(REAL_VARIANT_IDS)
check_file(GENERATED_FAMILY_IDS)
check_file(GENERATED_VARIANT_IDS)
check_file(LATENT_METADATA)


# ============================================================
# LOAD REAL MATRIX
# ============================================================

section("LOADING REAL DREBIN MATRIX")

real_sparse = sparse.load_npz(REAL_MATRIX)

print(f"Real matrix shape : {real_sparse.shape}")
print(f"Real NNZ          : {real_sparse.nnz}")

real_matrix_full = real_sparse.toarray().astype(np.uint8)

print(f"Real dense shape  : {real_matrix_full.shape}")


# ============================================================
# LOAD METADATA
# ============================================================

section("LOADING REAL METADATA")

metadata = pd.read_csv(LATENT_METADATA)

print(f"Metadata rows : {len(metadata)}")

required_columns = [
    "filename",
    "family",
    "variant",
    "feature_file",
    "family_id",
    "variant_id",
    "latent_index"
]

for col in required_columns:
    if col not in metadata.columns:
        raise RuntimeError(
            f"Missing metadata column: {col}"
        )

print("Metadata columns: OK")


# ============================================================
# MAP GAN DATASET ROWS TO FULL MATRIX
# ============================================================

section("MAPPING GAN TRAINING DATA")

real_family_ids = np.load(REAL_FAMILY_IDS)
real_variant_ids = np.load(REAL_VARIANT_IDS)

print(f"Full family IDs : {real_family_ids.shape}")
print(f"Full variant IDs: {real_variant_ids.shape}")

if len(real_family_ids) != len(real_variant_ids):
    raise RuntimeError(
        "Full family/variant ID arrays have different lengths."
    )

if len(metadata) != len(real_family_ids):
    raise RuntimeError(
        f"Metadata rows ({len(metadata)}) do not match "
        f"full family IDs ({len(real_family_ids)})."
    )

gan_latent_indices = metadata["latent_index"].to_numpy(dtype=np.int64)

if np.any(gan_latent_indices < 0):
    raise RuntimeError("Invalid negative latent_index found.")

if np.any(gan_latent_indices >= len(real_matrix_full)):
    raise RuntimeError(
        "latent_index points outside the real matrix."
    )

real_gan = real_matrix_full[gan_latent_indices]

real_gan_family = real_family_ids[gan_latent_indices]
real_gan_variant = real_variant_ids[gan_latent_indices]

print(f"GAN training samples : {len(real_gan)}")
print(f"GAN real matrix shape: {real_gan.shape}")
print("Mapping: OK")


# ============================================================
# LOAD GENERATED DATA
# ============================================================

section("LOADING GENERATED FEATURES")

generated = np.load(GENERATED_FEATURES)

generated_family = np.load(GENERATED_FAMILY_IDS)
generated_variant = np.load(GENERATED_VARIANT_IDS)

print(f"Generated shape : {generated.shape}")
print(f"Generated dtype : {generated.dtype}")

print(f"Generated family IDs  : {generated_family.shape}")
print(f"Generated variant IDs : {generated_variant.shape}")


# ============================================================
# VALIDATION
# ============================================================

section("VALIDATING GENERATED DATA")

if generated.ndim != 2:
    raise RuntimeError(
        f"Generated feature matrix must be 2-D. "
        f"Got shape {generated.shape}"
    )

if generated.shape[1] != real_gan.shape[1]:
    raise RuntimeError(
        f"Feature dimension mismatch: "
        f"generated={generated.shape[1]}, "
        f"real={real_gan.shape[1]}"
    )

if len(generated_family) != len(generated):
    raise RuntimeError(
        "Generated family IDs do not match generated samples."
    )

if len(generated_variant) != len(generated):
    raise RuntimeError(
        "Generated variant IDs do not match generated samples."
    )

if not np.all(np.isfinite(generated)):
    raise RuntimeError(
        "Generated feature matrix contains non-finite values."
    )

# Force binary
generated = (generated > 0).astype(np.uint8)

print("Generated feature alignment: OK")
print("Feature dimension: OK")
print("Finite-value check: OK")
print("Binary conversion: OK")


# ============================================================
# BASIC FEATURE STATISTICS
# ============================================================

section("FEATURE COUNT ANALYSIS")

real_counts = feature_counts(real_gan)
generated_counts = feature_counts(generated)

print()
print("REAL GAN DATA")
print(f"Samples : {len(real_counts)}")
print(f"Min     : {real_counts.min()}")
print(f"Max     : {real_counts.max()}")
print(f"Mean    : {real_counts.mean():.2f}")
print(f"Median  : {np.median(real_counts):.2f}")
print(f"Std     : {real_counts.std():.2f}")

print()
print("GENERATED DATA")
print(f"Samples : {len(generated_counts)}")
print(f"Min     : {generated_counts.min()}")
print(f"Max     : {generated_counts.max()}")
print(f"Mean    : {generated_counts.mean():.2f}")
print(f"Median  : {np.median(generated_counts):.2f}")
print(f"Std     : {generated_counts.std():.2f}")


# ============================================================
# FEATURE COUNT OVERLAP
# ============================================================

section("FEATURE DISTRIBUTION")

real_used = np.where(np.any(real_gan > 0, axis=0))[0]
generated_used = np.where(np.any(generated > 0, axis=0))[0]

real_set = set(real_used.tolist())
generated_set = set(generated_used.tolist())

common_features = real_set.intersection(generated_set)
only_real = real_set - generated_set
only_generated = generated_set - real_set

print(f"Real features used      : {len(real_set)}")
print(f"Generated features used : {len(generated_set)}")
print(f"Common features         : {len(common_features)}")
print(f"Only real               : {len(only_real)}")
print(f"Only generated          : {len(only_generated)}")

if len(real_set) > 0:
    coverage = len(common_features) / len(real_set)
else:
    coverage = 0.0

print(
    f"Generated coverage of real feature vocabulary: "
    f"{coverage * 100:.2f}%"
)


# ============================================================
# FEATURE FREQUENCY
# ============================================================

section("FEATURE FREQUENCY COMPARISON")

real_frequency = np.mean(real_gan > 0, axis=0)
generated_frequency = np.mean(generated > 0, axis=0)

frequency_difference = np.abs(
    real_frequency - generated_frequency
)

print(
    f"Mean absolute feature-frequency difference: "
    f"{frequency_difference.mean():.6f}"
)

print(
    f"Maximum feature-frequency difference: "
    f"{frequency_difference.max():.6f}"
)

# Correlation
if np.std(real_frequency) > 0 and np.std(generated_frequency) > 0:
    frequency_correlation = np.corrcoef(
        real_frequency,
        generated_frequency
    )[0, 1]
else:
    frequency_correlation = 0.0

print(
    f"Feature-frequency correlation: "
    f"{frequency_correlation:.6f}"
)


# ============================================================
# FAMILY-LEVEL ANALYSIS
# ============================================================

section("FAMILY-LEVEL QUALITY")

family_rows = []

families = sorted(
    set(real_gan_family.tolist())
    .union(set(generated_family.tolist()))
)

for family_id in families:

    real_mask = real_gan_family == family_id
    gen_mask = generated_family == family_id

    real_family = real_gan[real_mask]
    gen_family = generated[gen_mask]

    if len(real_family) == 0:
        continue

    if len(gen_family) == 0:
        print(
            f"Family {family_id}: NO GENERATED SAMPLES"
        )
        continue

    real_fc = feature_counts(real_family)
    gen_fc = feature_counts(gen_family)

    real_family_features = np.any(
        real_family > 0,
        axis=0
    )

    generated_family_features = np.any(
        gen_family > 0,
        axis=0
    )

    common = np.logical_and(
        real_family_features,
        generated_family_features
    ).sum()

    real_vocab = real_family_features.sum()

    family_coverage = (
        common / real_vocab
        if real_vocab > 0
        else 0.0
    )

    row = {
        "family_id": int(family_id),
        "real_samples": len(real_family),
        "generated_samples": len(gen_family),
        "real_mean_features": real_fc.mean(),
        "generated_mean_features": gen_fc.mean(),
        "real_median_features": np.median(real_fc),
        "generated_median_features": np.median(gen_fc),
        "real_std_features": real_fc.std(),
        "generated_std_features": gen_fc.std(),
        "feature_coverage": family_coverage,
    }

    family_rows.append(row)

    print()
    print(f"Family {family_id}")
    print(
        f"  Real samples       : {len(real_family)}"
    )
    print(
        f"  Generated samples  : {len(gen_family)}"
    )
    print(
        f"  Real mean features : "
        f"{real_fc.mean():.2f}"
    )
    print(
        f"  Gen mean features  : "
        f"{gen_fc.mean():.2f}"
    )
    print(
        f"  Real median        : "
        f"{np.median(real_fc):.2f}"
    )
    print(
        f"  Gen median         : "
        f"{np.median(gen_fc):.2f}"
    )
    print(
        f"  Feature coverage   : "
        f"{family_coverage * 100:.2f}%"
    )


family_df = pd.DataFrame(family_rows)


# ============================================================
# VARIANT-LEVEL ANALYSIS
# ============================================================

section("VARIANT-LEVEL QUALITY")

variant_rows = []

variants = sorted(
    set(real_gan_variant.tolist())
    .union(set(generated_variant.tolist()))
)

for variant_id in variants:

    real_mask = real_gan_variant == variant_id
    gen_mask = generated_variant == variant_id

    real_variant_data = real_gan[real_mask]
    gen_variant_data = generated[gen_mask]

    if len(real_variant_data) == 0:
        continue

    if len(gen_variant_data) == 0:
        continue

    real_fc = feature_counts(real_variant_data)
    gen_fc = feature_counts(gen_variant_data)

    real_variant_features = np.any(
        real_variant_data > 0,
        axis=0
    )

    gen_variant_features = np.any(
        gen_variant_data > 0,
        axis=0
    )

    common = np.logical_and(
        real_variant_features,
        gen_variant_features
    ).sum()

    real_vocab = real_variant_features.sum()

    coverage_variant = (
        common / real_vocab
        if real_vocab > 0
        else 0.0
    )

    variant_rows.append({
        "variant_id": int(variant_id),
        "real_samples": len(real_variant_data),
        "generated_samples": len(gen_variant_data),
        "real_mean_features": real_fc.mean(),
        "generated_mean_features": gen_fc.mean(),
        "real_median_features": np.median(real_fc),
        "generated_median_features": np.median(gen_fc),
        "real_std_features": real_fc.std(),
        "generated_std_features": gen_fc.std(),
        "feature_coverage": coverage_variant,
    })


variant_df = pd.DataFrame(variant_rows)

print(
    f"Variants evaluated: {len(variant_df)}"
)

if len(variant_df) > 0:
    print()
    print(
        f"Mean variant feature coverage: "
        f"{variant_df['feature_coverage'].mean() * 100:.2f}%"
    )

    print(
        f"Minimum variant feature coverage: "
        f"{variant_df['feature_coverage'].min() * 100:.2f}%"
    )

    print(
        f"Maximum variant feature coverage: "
        f"{variant_df['feature_coverage'].max() * 100:.2f}%"
    )


# ============================================================
# SAMPLE SIMILARITY
# ============================================================

section("GENERATED → REAL SIMILARITY")

print(
    "This compares every generated sample against the real "
    "GAN-training subset."
)

nearest_jaccard, nearest_cosine, nearest_hamming = (
    nearest_real_metrics(
        generated,
        real_gan
    )
)

print()
print("Nearest-real Jaccard similarity")
print(
    f"Mean   : {nearest_jaccard.mean():.6f}"
)
print(
    f"Median : {np.median(nearest_jaccard):.6f}"
)
print(
    f"Std    : {nearest_jaccard.std():.6f}"
)
print(
    f"Min    : {nearest_jaccard.min():.6f}"
)
print(
    f"Max    : {nearest_jaccard.max():.6f}"
)

print()
print("Nearest-real cosine similarity")
print(
    f"Mean   : {nearest_cosine.mean():.6f}"
)
print(
    f"Median : {np.median(nearest_cosine):.6f}"
)
print(
    f"Std    : {nearest_cosine.std():.6f}"
)
print(
    f"Min    : {nearest_cosine.min():.6f}"
)
print(
    f"Max    : {nearest_cosine.max():.6f}"
)

print()
print("Nearest-real Hamming distance")
print(
    f"Mean   : {nearest_hamming.mean():.2f}"
)
print(
    f"Median : {np.median(nearest_hamming):.2f}"
)
print(
    f"Min    : {nearest_hamming.min()}"
)
print(
    f"Max    : {nearest_hamming.max()}"
)


# ============================================================
# DUPLICATE / NEAR-DUPLICATE ANALYSIS
# ============================================================

section("GENERATED DUPLICATE ANALYSIS")

# Exact duplicates
unique_generated = np.unique(
    generated,
    axis=0
)

duplicate_count = (
    len(generated) - len(unique_generated)
)

duplicate_percentage = (
    duplicate_count / len(generated) * 100
)

print(
    f"Generated samples       : {len(generated)}"
)

print(
    f"Unique generated vectors: {len(unique_generated)}"
)

print(
    f"Exact duplicates        : {duplicate_count}"
)

print(
    f"Duplicate percentage    : "
    f"{duplicate_percentage:.2f}%"
)


# ============================================================
# RANDOM PAIR DIVERSITY
# ============================================================

section("GENERATED DIVERSITY")

rng = np.random.default_rng(42)

pair_count = min(
    5000,
    len(generated) * (len(generated) - 1) // 2
)

if len(generated) >= 2:

    random_i = rng.integers(
        0,
        len(generated),
        size=pair_count
    )

    random_j = rng.integers(
        0,
        len(generated),
        size=pair_count
    )

    valid = random_i != random_j

    random_i = random_i[valid]
    random_j = random_j[valid]

    pair_jaccard = []

    for i, j in zip(random_i, random_j):

        pair_jaccard.append(
            safe_jaccard(
                generated[i],
                generated[j]
            )
        )

    pair_jaccard = np.array(
        pair_jaccard,
        dtype=np.float32
    )

    print(
        f"Random pair count: {len(pair_jaccard)}"
    )

    print(
        f"Mean pair Jaccard   : "
        f"{pair_jaccard.mean():.6f}"
    )

    print(
        f"Median pair Jaccard : "
        f"{np.median(pair_jaccard):.6f}"
    )

    print(
        f"Minimum pair Jaccard : "
        f"{pair_jaccard.min():.6f}"
    )

    print(
        f"Maximum pair Jaccard : "
        f"{pair_jaccard.max():.6f}"
    )

else:
    pair_jaccard = np.array([])


# ============================================================
# QUALITY SCORE
# ============================================================

section("QUALITY SUMMARY")

mean_count_difference = abs(
    generated_counts.mean() -
    real_counts.mean()
)

relative_count_difference = (
    mean_count_difference /
    max(real_counts.mean(), 1)
)

print(
    f"Real mean feature count      : "
    f"{real_counts.mean():.2f}"
)

print(
    f"Generated mean feature count : "
    f"{generated_counts.mean():.2f}"
)

print(
    f"Absolute mean difference     : "
    f"{mean_count_difference:.2f}"
)

print(
    f"Relative mean difference     : "
    f"{relative_count_difference * 100:.2f}%"
)

print()
print(
    f"Feature vocabulary coverage  : "
    f"{coverage * 100:.2f}%"
)

print(
    f"Feature frequency correlation: "
    f"{frequency_correlation:.6f}"
)

print(
    f"Nearest-real Jaccard         : "
    f"{nearest_jaccard.mean():.6f}"
)

print(
    f"Nearest-real cosine          : "
    f"{nearest_cosine.mean():.6f}"
)

print(
    f"Generated exact duplicates   : "
    f"{duplicate_percentage:.2f}%"
)


# ============================================================
# SAVE SAMPLE-LEVEL RESULTS
# ============================================================

section("SAVING RESULTS")

sample_df = pd.DataFrame({
    "family_id": generated_family.astype(int),
    "variant_id": generated_variant.astype(int),
    "feature_count": generated_counts,
    "nearest_real_jaccard": nearest_jaccard,
    "nearest_real_cosine": nearest_cosine,
    "nearest_real_hamming": nearest_hamming
})

sample_file = os.path.join(
    OUTPUT_DIR,
    "generated_sample_quality.csv"
)

sample_df.to_csv(
    sample_file,
    index=False
)

print(f"Saved: {sample_file}")


# ============================================================
# SAVE FAMILY RESULTS
# ============================================================

family_file = os.path.join(
    OUTPUT_DIR,
    "family_quality.csv"
)

family_df.to_csv(
    family_file,
    index=False
)

print(f"Saved: {family_file}")


# ============================================================
# SAVE VARIANT RESULTS
# ============================================================

variant_file = os.path.join(
    OUTPUT_DIR,
    "variant_quality.csv"
)

variant_df.to_csv(
    variant_file,
    index=False
)

print(f"Saved: {variant_file}")


# ============================================================
# SAVE FEATURE FREQUENCIES
# ============================================================

feature_file = os.path.join(
    OUTPUT_DIR,
    "feature_frequency_comparison.csv"
)

feature_frequency_df = pd.DataFrame({
    "feature_index": np.arange(
        real_gan.shape[1]
    ),
    "real_frequency": real_frequency,
    "generated_frequency": generated_frequency,
    "absolute_difference": frequency_difference
})

feature_frequency_df.to_csv(
    feature_file,
    index=False
)

print(f"Saved: {feature_file}")


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "real_samples": len(real_gan),
    "generated_samples": len(generated),
    "feature_dimensions": generated.shape[1],

    "real_min_features": int(real_counts.min()),
    "real_max_features": int(real_counts.max()),
    "real_mean_features": float(real_counts.mean()),
    "real_median_features": float(np.median(real_counts)),
    "real_std_features": float(real_counts.std()),

    "generated_min_features": int(generated_counts.min()),
    "generated_max_features": int(generated_counts.max()),
    "generated_mean_features": float(generated_counts.mean()),
    "generated_median_features": float(np.median(generated_counts)),
    "generated_std_features": float(generated_counts.std()),

    "feature_vocabulary_real": len(real_set),
    "feature_vocabulary_generated": len(generated_set),
    "common_features": len(common_features),
    "real_only_features": len(only_real),
    "generated_only_features": len(only_generated),

    "feature_coverage": float(coverage),

    "feature_frequency_mae": float(
        frequency_difference.mean()
    ),

    "feature_frequency_correlation": float(
        frequency_correlation
    ),

    "nearest_real_jaccard_mean": float(
        nearest_jaccard.mean()
    ),

    "nearest_real_jaccard_median": float(
        np.median(nearest_jaccard)
    ),

    "nearest_real_cosine_mean": float(
        nearest_cosine.mean()
    ),

    "nearest_real_cosine_median": float(
        np.median(nearest_cosine)
    ),

    "nearest_real_hamming_mean": float(
        nearest_hamming.mean()
    ),

    "exact_duplicate_percentage": float(
        duplicate_percentage
    ),

    "random_pair_jaccard_mean": (
        float(pair_jaccard.mean())
        if len(pair_jaccard) > 0
        else 0.0
    )
}

summary_df = pd.DataFrame(
    [summary]
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "quality_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)

print(f"Saved: {summary_file}")


# ============================================================
# FINAL
# ============================================================

section("FINAL SUMMARY")

print(
    f"Real GAN samples              : {len(real_gan)}"
)

print(
    f"Generated samples             : {len(generated)}"
)

print(
    f"Drebin dimensions             : {generated.shape[1]}"
)

print(
    f"Real mean features/sample     : "
    f"{real_counts.mean():.2f}"
)

print(
    f"Generated mean features/sample: "
    f"{generated_counts.mean():.2f}"
)

print(
    f"Feature vocabulary coverage   : "
    f"{coverage * 100:.2f}%"
)

print(
    f"Frequency correlation         : "
    f"{frequency_correlation:.6f}"
)

print(
    f"Nearest-real Jaccard          : "
    f"{nearest_jaccard.mean():.6f}"
)

print(
    f"Nearest-real cosine           : "
    f"{nearest_cosine.mean():.6f}"
)

print(
    f"Exact duplicate percentage    : "
    f"{duplicate_percentage:.2f}%"
)

print()
print("Output directory:")
print(OUTPUT_DIR)

print()
print("=" * 70)
print("DONE")
print("=" * 70)