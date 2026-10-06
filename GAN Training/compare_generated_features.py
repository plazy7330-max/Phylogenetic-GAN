import os
import numpy as np
import pandas as pd
from scipy import sparse

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

REAL_MATRIX = os.path.join(BASE_DIR, "drebin_matrix.npz")

GENERATED_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation"
)

GENERATED_FEATURES = os.path.join(
    GENERATED_DIR,
    "decoded",
    "decoded_feature_matrix.npy"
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
    GENERATED_DIR,
    "generated_family_ids.npy"
)

GENERATED_VARIANT_IDS = os.path.join(
    GENERATED_DIR,
    "generated_variant_ids.npy"
)

VOCABULARY = os.path.join(
    BASE_DIR,
    "drebin_vocabulary.txt"
)

OUTPUT_DIR = os.path.join(
    GENERATED_DIR,
    "feature_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def load_sparse_npz(path):
    data = np.load(path, allow_pickle=True)

    if "indices" not in data or "indptr" not in data or "shape" not in data:
        raise RuntimeError(
            "The NPZ does not contain the expected SciPy sparse matrix."
        )

    shape = tuple(data["shape"])

    matrix = sparse.csr_matrix(
        (
            data["data"],
            data["indices"],
            data["indptr"]
        ),
        shape=shape
    )

    return matrix


# ============================================================
# START
# ============================================================

print("=" * 70)
print("REAL VS GENERATED DREBIN FEATURE ANALYSIS")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

section("CHECKING FILES")

files = {
    "Real matrix": REAL_MATRIX,
    "Generated features": GENERATED_FEATURES,
    "Real family IDs": REAL_FAMILY_IDS,
    "Real variant IDs": REAL_VARIANT_IDS,
    "Generated family IDs": GENERATED_FAMILY_IDS,
    "Generated variant IDs": GENERATED_VARIANT_IDS,
    "Vocabulary": VOCABULARY,
}

for name, path in files.items():

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{name} not found:\n{path}"
        )

    print(f"Found: {path}")


# ============================================================
# LOAD REAL MATRIX
# ============================================================

section("LOADING REAL DATA")

real_matrix = load_sparse_npz(REAL_MATRIX)

print(f"Real matrix shape : {real_matrix.shape}")
print(f"Real non-zero     : {real_matrix.nnz}")


# ============================================================
# LOAD GAN IDS
# ============================================================

section("LOADING GAN DATASET IDS")

real_family_ids = np.load(
    REAL_FAMILY_IDS,
    allow_pickle=True
)

real_variant_ids = np.load(
    REAL_VARIANT_IDS,
    allow_pickle=True
)

print(f"GAN family IDs    : {real_family_ids.shape}")
print(f"GAN variant IDs   : {real_variant_ids.shape}")


# ============================================================
# IMPORTANT:
# THE GAN IDS REPRESENT THE 1839 SELECTED ROWS.
#
# WE NEED TO KNOW WHICH ROWS OF THE 3475 MATRIX THEY BELONG TO.
#
# The latent metadata contains latent_index, which corresponds
# directly to the selected 1839-row GAN dataset.
#
# We therefore load the GAN latent metadata and use the
# feature_file / filename information to map back to the
# original 3475-row matrix through metadata.csv.
# ============================================================

section("LOADING METADATA")

METADATA = os.path.join(
    BASE_DIR,
    "metadata.csv"
)

LATENT_METADATA = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "latent_metadata.csv"
)

if not os.path.exists(METADATA):
    raise FileNotFoundError(
        f"Missing:\n{METADATA}"
    )

if not os.path.exists(LATENT_METADATA):
    raise FileNotFoundError(
        f"Missing:\n{LATENT_METADATA}"
    )

metadata = pd.read_csv(METADATA)
latent_metadata = pd.read_csv(LATENT_METADATA)

print(f"Full metadata rows : {len(metadata)}")
print(f"GAN metadata rows  : {len(latent_metadata)}")


# ============================================================
# LOAD GENERATED
# ============================================================

section("LOADING GENERATED DATA")

generated = np.load(
    GENERATED_FEATURES,
    allow_pickle=False
)

generated_family_ids = np.load(
    GENERATED_FAMILY_IDS,
    allow_pickle=True
)

generated_variant_ids = np.load(
    GENERATED_VARIANT_IDS,
    allow_pickle=True
)

print(f"Generated shape   : {generated.shape}")
print(f"Generated dtype   : {generated.dtype}")
print(f"Generated family  : {generated_family_ids.shape}")
print(f"Generated variant : {generated_variant_ids.shape}")


# ============================================================
# VALIDATE GENERATED DATA
# ============================================================

section("VALIDATING GENERATED DATA")

if generated.ndim != 2:
    raise RuntimeError(
        f"Generated feature matrix must be 2D. "
        f"Got {generated.ndim}D."
    )

if len(generated_family_ids) != generated.shape[0]:
    raise RuntimeError(
        "Generated family IDs do not match generated rows."
    )

if len(generated_variant_ids) != generated.shape[0]:
    raise RuntimeError(
        "Generated variant IDs do not match generated rows."
    )

if generated.shape[1] != real_matrix.shape[1]:
    raise RuntimeError(
        f"Feature dimension mismatch:\n"
        f"Real: {real_matrix.shape[1]}\n"
        f"Generated: {generated.shape[1]}"
    )

print("Generated feature alignment: OK")
print("Generated feature dimension: OK")


# ============================================================
# MAP GAN DATASET BACK TO FULL 3475 MATRIX
# ============================================================

section("MAPPING GAN DATASET TO FULL DREBIN MATRIX")

# The GAN latent metadata has filename.
# The full metadata also has filename.

if "filename" not in metadata.columns:
    raise RuntimeError(
        "metadata.csv does not contain a 'filename' column."
    )

if "filename" not in latent_metadata.columns:
    raise RuntimeError(
        "latent_metadata.csv does not contain a 'filename' column."
    )

# Create lookup from filename -> original matrix row
metadata_filename_to_row = {}

for idx, filename in enumerate(metadata["filename"].astype(str)):
    metadata_filename_to_row[filename] = idx


selected_rows = []

missing = []

for filename in latent_metadata["filename"].astype(str):

    if filename not in metadata_filename_to_row:
        missing.append(filename)
    else:
        selected_rows.append(
            metadata_filename_to_row[filename]
        )


if len(missing) > 0:

    print()
    print(
        f"WARNING: {len(missing)} GAN files were not found "
        f"in metadata.csv."
    )

    for filename in missing[:10]:
        print("  ", filename)

    raise RuntimeError(
        "Could not map all GAN samples back to the "
        "3475-row real matrix."
    )


selected_rows = np.asarray(
    selected_rows,
    dtype=np.int64
)

print(f"Selected GAN rows : {len(selected_rows)}")
print(f"Full matrix rows  : {real_matrix.shape[0]}")

if len(selected_rows) != len(real_family_ids):
    raise RuntimeError(
        f"Mapped rows ({len(selected_rows)}) do not match "
        f"GAN IDs ({len(real_family_ids)})."
    )

print("GAN → real matrix mapping: OK")


# ============================================================
# EXTRACT REAL GAN SUBSET
# ============================================================

section("EXTRACTING REAL GAN SUBSET")

real_gan_matrix = real_matrix[selected_rows]

print(f"Real GAN subset shape : {real_gan_matrix.shape}")
print(f"Real GAN subset NNZ   : {real_gan_matrix.nnz}")


# ============================================================
# REAL FEATURE STATISTICS
# ============================================================

section("REAL FEATURE STATISTICS")

real_feature_counts = np.asarray(
    real_gan_matrix.sum(axis=1)
).flatten()

print(
    f"Min features/APK    : "
    f"{real_feature_counts.min():.2f}"
)

print(
    f"Max features/APK    : "
    f"{real_feature_counts.max():.2f}"
)

print(
    f"Mean features/APK   : "
    f"{real_feature_counts.mean():.2f}"
)

print(
    f"Median features/APK : "
    f"{np.median(real_feature_counts):.2f}"
)


# ============================================================
# GENERATED FEATURE STATISTICS
# ============================================================

section("GENERATED FEATURE STATISTICS")

# Decoded output may be probabilities.
# Threshold at 0.5 to obtain binary Drebin features.

generated_binary = (
    generated >= 0.5
).astype(np.uint8)

generated_feature_counts = (
    generated_binary.sum(axis=1)
)

print(
    f"Min features/sample    : "
    f"{generated_feature_counts.min()}"
)

print(
    f"Max features/sample    : "
    f"{generated_feature_counts.max()}"
)

print(
    f"Mean features/sample   : "
    f"{generated_feature_counts.mean():.2f}"
)

print(
    f"Median features/sample : "
    f"{np.median(generated_feature_counts):.2f}"
)


# ============================================================
# FEATURE COUNT COMPARISON
# ============================================================

section("FEATURE COUNT COMPARISON")

print(
    f"Real mean       : "
    f"{real_feature_counts.mean():.2f}"
)

print(
    f"Generated mean  : "
    f"{generated_feature_counts.mean():.2f}"
)

print(
    f"Mean difference : "
    f"{generated_feature_counts.mean() - real_feature_counts.mean():.2f}"
)

print()

print(
    f"Real median       : "
    f"{np.median(real_feature_counts):.2f}"
)

print(
    f"Generated median  : "
    f"{np.median(generated_feature_counts):.2f}"
)


# ============================================================
# FEATURE FREQUENCY
# ============================================================

section("FEATURE FREQUENCY ANALYSIS")

real_feature_frequency = np.asarray(
    real_gan_matrix.sum(axis=0)
).flatten()

generated_feature_frequency = (
    generated_binary.sum(axis=0)
)

real_used = real_feature_frequency > 0
generated_used = generated_feature_frequency > 0

print(
    f"Features used by real samples      : "
    f"{real_used.sum()}"
)

print(
    f"Features used by generated samples : "
    f"{generated_used.sum()}"
)

both_used = real_used & generated_used

print(
    f"Features used by both              : "
    f"{both_used.sum()}"
)

only_real = real_used & ~generated_used

print(
    f"Features only in real              : "
    f"{only_real.sum()}"
)

only_generated = generated_used & ~real_used

print(
    f"Features only in generated         : "
    f"{only_generated.sum()}"
)


# ============================================================
# FEATURE COVERAGE
# ============================================================

section("GENERATED FEATURE COVERAGE")

if real_used.sum() > 0:

    coverage = (
        both_used.sum() /
        real_used.sum()
    ) * 100

else:
    coverage = 0.0

print(
    f"Real feature coverage by generated data: "
    f"{coverage:.2f}%"
)


# ============================================================
# FAMILY DISTRIBUTION
# ============================================================

section("FAMILY DISTRIBUTION")

family_names = {
    0: "BaseBridge",
    1: "DroidKungFu",
    2: "FakeInstaller",
    3: "GinMaster",
    4: "Opfake",
    5: "Plankton"
}

family_rows = []

for family_id in sorted(
    np.unique(real_family_ids)
):

    real_count = np.sum(
        real_family_ids == family_id
    )

    generated_count = np.sum(
        generated_family_ids == family_id
    )

    family_name = family_names.get(
        int(family_id),
        f"Family_{family_id}"
    )

    print(
        f"{family_name:<18} "
        f"Real={real_count:4d} "
        f"Generated={generated_count:5d}"
    )

    family_rows.append({
        "family_id": int(family_id),
        "family": family_name,
        "real_samples": int(real_count),
        "generated_samples": int(generated_count)
    })


pd.DataFrame(
    family_rows
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "family_distribution.csv"
    ),
    index=False
)


# ============================================================
# VARIANT DISTRIBUTION
# ============================================================

section("VARIANT DISTRIBUTION")

real_variant_counts = pd.Series(
    real_variant_ids
).value_counts().sort_index()

generated_variant_counts = pd.Series(
    generated_variant_ids
).value_counts().sort_index()

variant_rows = []

all_variants = sorted(
    set(real_variant_counts.index) |
    set(generated_variant_counts.index)
)

for variant_id in all_variants:

    rc = int(
        real_variant_counts.get(
            variant_id,
            0
        )
    )

    gc = int(
        generated_variant_counts.get(
            variant_id,
            0
        )
    )

    print(
        f"Variant {int(variant_id):3d} "
        f"Real={rc:4d} "
        f"Generated={gc:4d}"
    )

    variant_rows.append({
        "variant_id": int(variant_id),
        "real_samples": rc,
        "generated_samples": gc
    })


pd.DataFrame(
    variant_rows
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "variant_distribution.csv"
    ),
    index=False
)


# ============================================================
# SAVE REAL GAN SUBSET
# ============================================================

section("SAVING REAL GAN SUBSET")

real_subset_path = os.path.join(
    OUTPUT_DIR,
    "real_gan_subset.npz"
)

sparse.save_npz(
    real_subset_path,
    real_gan_matrix
)

print(
    f"Saved:\n{real_subset_path}"
)


# ============================================================
# SAVE GENERATED BINARY FEATURES
# ============================================================

generated_binary_path = os.path.join(
    OUTPUT_DIR,
    "generated_binary_features.npy"
)

np.save(
    generated_binary_path,
    generated_binary
)

print(
    f"Saved:\n{generated_binary_path}"
)


# ============================================================
# SAVE FEATURE STATISTICS
# ============================================================

feature_stats = pd.DataFrame({
    "feature_index": np.arange(
        real_matrix.shape[1]
    ),

    "real_frequency": real_feature_frequency,

    "generated_frequency":
        generated_feature_frequency
})

feature_stats["real_used"] = (
    feature_stats["real_frequency"] > 0
)

feature_stats["generated_used"] = (
    feature_stats["generated_frequency"] > 0
)

feature_stats["both_used"] = (
    feature_stats["real_used"] &
    feature_stats["generated_used"]
)

feature_stats.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_frequency_comparison.csv"
    ),
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

section("FINAL SUMMARY")

print(
    f"Full real APKs          : "
    f"{real_matrix.shape[0]}"
)

print(
    f"GAN real APKs           : "
    f"{real_gan_matrix.shape[0]}"
)

print(
    f"Generated samples       : "
    f"{generated.shape[0]}"
)

print(
    f"Drebin dimensions       : "
    f"{real_matrix.shape[1]}"
)

print(
    f"Real features used      : "
    f"{real_used.sum()}"
)

print(
    f"Generated features used : "
    f"{generated_used.sum()}"
)

print(
    f"Common features         : "
    f"{both_used.sum()}"
)

print(
    f"Feature coverage        : "
    f"{coverage:.2f}%"
)

print()
print("Output directory:")
print(OUTPUT_DIR)

print()
print("=" * 70)
print("DONE")
print("=" * 70)