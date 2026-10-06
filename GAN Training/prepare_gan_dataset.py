import os
import csv
import numpy as np
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

MATRIX_FILE = os.path.join(
    BASE_DIR,
    "drebin_matrix.npz"
)

METADATA_FILE = os.path.join(
    BASE_DIR,
    "metadata.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset"
)

# Minimum number of APKs required for a variant
MIN_VARIANT_SAMPLES = 6


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("PREPARING GAN DATASET")
print("=" * 70)


# ============================================================
# CHECK INPUT FILES
# ============================================================

if not os.path.isfile(MATRIX_FILE):
    raise FileNotFoundError(
        f"drebin_matrix.npz not found:\n{MATRIX_FILE}"
    )

if not os.path.isfile(METADATA_FILE):
    raise FileNotFoundError(
        f"metadata.csv not found:\n{METADATA_FILE}"
    )


# ============================================================
# LOAD MATRIX
# ============================================================

print()
print("=" * 70)
print("LOADING DREBIN MATRIX")
print("=" * 70)

matrix_data = np.load(
    MATRIX_FILE
)

# Handle either a saved sparse matrix or a normal numpy array
if "data" in matrix_data.files and "indices" in matrix_data.files:

    # Sparse matrix saved using scipy.sparse.save_npz
    from scipy.sparse import load_npz

    X = load_npz(
        MATRIX_FILE
    )

else:

    # Normal numpy array
    if "arr_0" in matrix_data.files:
        X = matrix_data["arr_0"]
    else:
        X = matrix_data[matrix_data.files[0]]


print(
    f"Matrix shape: {X.shape}"
)


# ============================================================
# LOAD METADATA
# ============================================================

print()
print("=" * 70)
print("LOADING METADATA")
print("=" * 70)


with open(
    METADATA_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    metadata = list(reader)


print(
    f"Metadata rows: {len(metadata)}"
)


# ============================================================
# CHECK ALIGNMENT
# ============================================================

if X.shape[0] != len(metadata):

    raise ValueError(
        "\nERROR: Matrix rows and metadata rows do not match!\n"
        f"Matrix rows : {X.shape[0]}\n"
        f"Metadata rows: {len(metadata)}\n"
    )


print(
    "Matrix / metadata alignment: OK"
)


# ============================================================
# DETERMINE COLUMN NAMES
# ============================================================

print()
print("=" * 70)
print("CHECKING METADATA COLUMNS")
print("=" * 70)

print(
    "Columns:"
)

for column in metadata[0].keys():
    print(
        f"  {column}"
    )


# ============================================================
# IDENTIFY REQUIRED COLUMNS
# ============================================================

def find_column(possible_names):

    available = {
        c.lower().strip(): c
        for c in metadata[0].keys()
    }

    for name in possible_names:

        if name.lower() in available:
            return available[name.lower()]

    return None


apk_column = find_column(
    [
        "apk",
        "apk_name",
        "filename",
        "file",
        "name"
    ]
)

family_column = find_column(
    [
        "family"
    ]
)

variant_column = find_column(
    [
        "variant"
    ]
)


if family_column is None:

    raise ValueError(
        "Could not find a 'family' column in metadata.csv"
    )


if variant_column is None:

    raise ValueError(
        "Could not find a 'variant' column in metadata.csv"
    )


print()
print(
    f"APK column     : {apk_column}"
)

print(
    f"Family column  : {family_column}"
)

print(
    f"Variant column : {variant_column}"
)


# ============================================================
# COUNT VARIANTS
# ============================================================

print()
print("=" * 70)
print("COUNTING VARIANTS")
print("=" * 70)


variant_counts = Counter()

for row in metadata:

    family = row[family_column].strip()
    variant = row[variant_column].strip()

    if family and variant:

        # Family + variant is treated as one condition
        key = (
            family,
            variant
        )

        variant_counts[key] += 1


print(
    f"Total family/variant combinations: "
    f"{len(variant_counts)}"
)


# ============================================================
# SELECT USABLE VARIANTS
# ============================================================

usable_variants = {
    key: count
    for key, count in variant_counts.items()
    if count >= MIN_VARIANT_SAMPLES
}


print()
print(
    f"Minimum APKs per variant: "
    f"{MIN_VARIANT_SAMPLES}"
)

print(
    f"Usable variants: "
    f"{len(usable_variants)}"
)

print(
    f"Variants excluded: "
    f"{len(variant_counts) - len(usable_variants)}"
)


# ============================================================
# SELECT MATRIX ROWS
# ============================================================

selected_indices = []

selected_metadata = []

excluded_no_variant = 0
excluded_small_variant = 0


for index, row in enumerate(metadata):

    family = row[family_column].strip()
    variant = row[variant_column].strip()


    # No family or variant
    if not family or not variant:

        excluded_no_variant += 1

        continue


    key = (
        family,
        variant
    )


    # Variant does not have enough samples
    if key not in usable_variants:

        excluded_small_variant += 1

        continue


    selected_indices.append(
        index
    )

    selected_metadata.append(
        row
    )


print()
print("=" * 70)
print("SELECTION SUMMARY")
print("=" * 70)

print(
    f"Original APKs             : {len(metadata)}"
)

print(
    f"Selected APKs             : {len(selected_indices)}"
)

print(
    f"Without family/variant    : {excluded_no_variant}"
)

print(
    f"Small variants excluded   : {excluded_small_variant}"
)


# ============================================================
# EXTRACT MATRIX
# ============================================================

print()
print("=" * 70)
print("CREATING GAN MATRIX")
print("=" * 70)


if hasattr(X, "tocsr"):

    # Sparse matrix
    X_gan = X[selected_indices].tocsr()

else:

    X_gan = X[
        selected_indices
    ]


print(
    f"GAN matrix shape: "
    f"{X_gan.shape}"
)


# ============================================================
# CREATE FAMILY ENCODING
# ============================================================

print()
print("=" * 70)
print("CREATING FAMILY ENCODING")
print("=" * 70)


families = sorted(
    set(
        row[family_column].strip()
        for row in selected_metadata
    )
)


family_to_id = {
    family: i
    for i, family in enumerate(families)
}


print(
    f"Number of families: "
    f"{len(families)}"
)


for family, family_id in family_to_id.items():

    print(
        f"{family:20s} -> {family_id}"
    )


family_ids = np.array(
    [
        family_to_id[
            row[family_column].strip()
        ]
        for row in selected_metadata
    ],
    dtype=np.int64
)


# ============================================================
# CREATE VARIANT ENCODING
# ============================================================

print()
print("=" * 70)
print("CREATING VARIANT ENCODING")
print("=" * 70)


# IMPORTANT:
# Variants are identified as family + variant.
#
# This prevents two different families having the same
# variant name from accidentally becoming the same condition.

variant_keys = sorted(
    usable_variants.keys()
)


variant_to_id = {
    key: i
    for i, key in enumerate(variant_keys)
}


print(
    f"Number of usable variants: "
    f"{len(variant_to_id)}"
)


variant_ids = np.array(
    [
        variant_to_id[
            (
                row[family_column].strip(),
                row[variant_column].strip()
            )
        ]
        for row in selected_metadata
    ],
    dtype=np.int64
)


# ============================================================
# CREATE ONE-HOT FAMILY MATRIX
# ============================================================

family_onehot = np.zeros(
    (
        len(selected_metadata),
        len(families)
    ),
    dtype=np.float32
)


family_onehot[
    np.arange(len(selected_metadata)),
    family_ids
] = 1.0


# ============================================================
# CREATE ONE-HOT VARIANT MATRIX
# ============================================================

variant_onehot = np.zeros(
    (
        len(selected_metadata),
        len(variant_to_id)
    ),
    dtype=np.float32
)


variant_onehot[
    np.arange(len(selected_metadata)),
    variant_ids
] = 1.0


# ============================================================
# SAVE MATRIX
# ============================================================

print()
print("=" * 70)
print("SAVING GAN DATASET")
print("=" * 70)


gan_matrix_file = os.path.join(
    OUTPUT_DIR,
    "gan_drebin_matrix.npz"
)


if hasattr(X_gan, "tocsr"):

    from scipy.sparse import save_npz

    save_npz(
        gan_matrix_file,
        X_gan
    )

else:

    np.savez_compressed(
        gan_matrix_file,
        X=X_gan
    )


# ============================================================
# SAVE FAMILY IDS
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "family_ids.npy"
    ),
    family_ids
)


# ============================================================
# SAVE VARIANT IDS
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "variant_ids.npy"
    ),
    variant_ids
)


# ============================================================
# SAVE ONE-HOT ENCODINGS
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "family_onehot.npy"
    ),
    family_onehot
)


np.save(
    os.path.join(
        OUTPUT_DIR,
        "variant_onehot.npy"
    ),
    variant_onehot
)


# ============================================================
# SAVE FAMILY VOCABULARY
# ============================================================

family_vocab_file = os.path.join(
    OUTPUT_DIR,
    "family_vocabulary.csv"
)


with open(
    family_vocab_file,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "family_id",
            "family"
        ]
    )

    for family, family_id in sorted(
        family_to_id.items(),
        key=lambda x: x[1]
    ):

        writer.writerow(
            [
                family_id,
                family
            ]
        )


# ============================================================
# SAVE VARIANT VOCABULARY
# ============================================================

variant_vocab_file = os.path.join(
    OUTPUT_DIR,
    "variant_vocabulary.csv"
)


with open(
    variant_vocab_file,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "variant_id",
            "family",
            "variant",
            "apk_count"
        ]
    )


    for (
        family,
        variant
    ), variant_id in sorted(
        variant_to_id.items(),
        key=lambda x: x[1]
    ):

        writer.writerow(
            [
                variant_id,
                family,
                variant,
                usable_variants[
                    (
                        family,
                        variant
                    )
                ]
            ]
        )


# ============================================================
# SAVE GAN METADATA
# ============================================================

gan_metadata_file = os.path.join(
    OUTPUT_DIR,
    "gan_metadata.csv"
)


with open(
    gan_metadata_file,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    fieldnames = list(
        selected_metadata[0].keys()
    )

    # Add numerical encodings
    fieldnames.extend(
        [
            "family_id",
            "variant_id"
        ]
    )


    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()


    for i, row in enumerate(
        selected_metadata
    ):

        output_row = dict(row)

        output_row[
            "family_id"
        ] = family_ids[i]

        output_row[
            "variant_id"
        ] = variant_ids[i]

        writer.writerow(
            output_row
        )


# ============================================================
# VERIFY DATASET
# ============================================================

print()
print("=" * 70)
print("VERIFYING GAN DATASET")
print("=" * 70)


print(
    f"Matrix rows       : {X_gan.shape[0]}"
)

print(
    f"Matrix columns    : {X_gan.shape[1]}"
)

print(
    f"Family IDs        : {len(family_ids)}"
)

print(
    f"Variant IDs       : {len(variant_ids)}"
)

print(
    f"Family one-hot    : {family_onehot.shape}"
)

print(
    f"Variant one-hot   : {variant_onehot.shape}"
)


# Verify alignment
assert X_gan.shape[0] == len(
    selected_metadata
)

assert len(family_ids) == X_gan.shape[0]

assert len(variant_ids) == X_gan.shape[0]

assert family_onehot.shape[0] == X_gan.shape[0]

assert variant_onehot.shape[0] == X_gan.shape[0]


# Verify one-hot
assert np.all(
    family_onehot.sum(axis=1) == 1
)

assert np.all(
    variant_onehot.sum(axis=1) == 1
)


print()
print(
    "Matrix / metadata alignment: OK"
)

print(
    "Family one-hot validation: OK"
)

print(
    "Variant one-hot validation: OK"
)


# ============================================================
# FAMILY COUNTS IN GAN DATASET
# ============================================================

print()
print("=" * 70)
print("GAN DATASET FAMILY COUNTS")
print("=" * 70)


gan_family_counts = Counter(
    family_ids
)


for family, family_id in sorted(
    family_to_id.items(),
    key=lambda x: x[1]
):

    print(
        f"{family:20s}: "
        f"{gan_family_counts[family_id]}"
    )


# ============================================================
# VARIANT COUNTS
# ============================================================

print()
print("=" * 70)
print("GAN DATASET VARIANT COUNTS")
print("=" * 70)


gan_variant_counts = Counter(
    variant_ids
)


for (
    family,
    variant
), variant_id in sorted(
    variant_to_id.items(),
    key=lambda x: x[1]
):

    print(
        f"{variant_id:3d} | "
        f"{family:20s} | "
        f"{variant:25s} | "
        f"{gan_variant_counts[variant_id]:4d}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL GAN DATASET SUMMARY")
print("=" * 70)

print(
    f"Original APKs       : {len(metadata)}"
)

print(
    f"GAN APKs            : {len(selected_metadata)}"
)

print(
    f"Features            : {X_gan.shape[1]}"
)

print(
    f"Families            : {len(families)}"
)

print(
    f"Usable variants     : {len(variant_to_id)}"
)

print(
    f"Minimum variant size: {MIN_VARIANT_SAMPLES}"
)

print()
print(
    "OUTPUT DIRECTORY:"
)

print(
    OUTPUT_DIR
)

print()
print(
    "FILES:"
)

print(
    "  gan_drebin_matrix.npz"
)

print(
    "  family_ids.npy"
)

print(
    "  variant_ids.npy"
)

print(
    "  family_onehot.npy"
)

print(
    "  variant_onehot.npy"
)

print(
    "  family_vocabulary.csv"
)

print(
    "  variant_vocabulary.csv"
)

print(
    "  gan_metadata.csv"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)