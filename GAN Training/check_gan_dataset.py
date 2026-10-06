import os
import csv
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"
GAN_DIR = os.path.join(BASE_DIR, "gan_dataset")

LATENT_FILE = os.path.join(
    GAN_DIR,
    "latent_vectors.npy"
)

METADATA_FILE = os.path.join(
    GAN_DIR,
    "latent_metadata.csv"
)

FAMILY_IDS_FILE = os.path.join(
    GAN_DIR,
    "family_ids.npy"
)

VARIANT_IDS_FILE = os.path.join(
    GAN_DIR,
    "variant_ids.npy"
)

OUTPUT_FILE = os.path.join(
    GAN_DIR,
    "gan_conditioning_data.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("GAN CONDITIONING DATASET CHECK")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

required_files = [
    LATENT_FILE,
    METADATA_FILE,
    FAMILY_IDS_FILE,
    VARIANT_IDS_FILE
]

for file in required_files:

    if not os.path.isfile(file):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{file}"
        )


# ============================================================
# LOAD DATA
# ============================================================

print()
print("=" * 70)
print("LOADING DATA")
print("=" * 70)


latent_vectors = np.load(
    LATENT_FILE
)

family_ids = np.load(
    FAMILY_IDS_FILE
)

variant_ids = np.load(
    VARIANT_IDS_FILE
)


print(
    f"Latent vectors : {latent_vectors.shape}"
)

print(
    f"Family IDs     : {family_ids.shape}"
)

print(
    f"Variant IDs    : {variant_ids.shape}"
)


# ============================================================
# BASIC CHECKS
# ============================================================

print()
print("=" * 70)
print("CHECKING ALIGNMENT")
print("=" * 70)


num_samples = latent_vectors.shape[0]


if len(family_ids) != num_samples:

    raise ValueError(
        "Family IDs do not match latent vector count."
    )


if len(variant_ids) != num_samples:

    raise ValueError(
        "Variant IDs do not match latent vector count."
    )


if latent_vectors.ndim != 2:

    raise ValueError(
        "Latent vectors are not a 2-D matrix."
    )


if latent_vectors.shape[1] != 64:

    raise ValueError(
        f"Expected 64 latent dimensions, "
        f"found {latent_vectors.shape[1]}"
    )


if np.isnan(latent_vectors).any():

    raise ValueError(
        "Latent vectors contain NaN values."
    )


if np.isinf(latent_vectors).any():

    raise ValueError(
        "Latent vectors contain infinite values."
    )


print(
    "Latent / family / variant alignment: OK"
)


# ============================================================
# LOAD LATENT METADATA
# ============================================================

print()
print("=" * 70)
print("CHECKING LATENT METADATA")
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
    f"Metadata rows : {len(metadata)}"
)


if len(metadata) != num_samples:

    raise ValueError(
        "latent_metadata.csv does not contain "
        "the same number of rows as latent_vectors.npy."
    )


print(
    "Metadata alignment: OK"
)


# ============================================================
# DISPLAY METADATA COLUMNS
# ============================================================

print()
print(
    "Metadata columns:"
)

for column in metadata[0].keys():

    print(
        f"  {column}"
    )


# ============================================================
# FAMILY DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("FAMILY DISTRIBUTION")
print("=" * 70)


unique_families, family_counts = np.unique(
    family_ids,
    return_counts=True
)


print(
    f"Number of families: "
    f"{len(unique_families)}"
)

print()


for family_id, count in zip(
    unique_families,
    family_counts
):

    print(
        f"Family {family_id:2d}"
        f" : {count:4d} APKs"
    )


# ============================================================
# VARIANT DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("VARIANT DISTRIBUTION")
print("=" * 70)


unique_variants, variant_counts = np.unique(
    variant_ids,
    return_counts=True
)


print(
    f"Number of variants: "
    f"{len(unique_variants)}"
)

print(
    f"Minimum variant size: "
    f"{variant_counts.min()}"
)

print(
    f"Maximum variant size: "
    f"{variant_counts.max()}"
)

print(
    f"Mean variant size   : "
    f"{variant_counts.mean():.2f}"
)

print(
    f"Median variant size : "
    f"{np.median(variant_counts):.2f}"
)


# ============================================================
# VARIANT -> FAMILY CONSISTENCY
# ============================================================

print()
print("=" * 70)
print("CHECKING VARIANT → FAMILY CONSISTENCY")
print("=" * 70)


inconsistent_variants = []


for variant in unique_variants:

    mask = (
        variant_ids == variant
    )

    families_for_variant = np.unique(
        family_ids[mask]
    )


    if len(families_for_variant) != 1:

        inconsistent_variants.append(
            (
                int(variant),
                families_for_variant.tolist()
            )
        )


if len(inconsistent_variants) == 0:

    print(
        "Every variant belongs to exactly one family."
    )

    print(
        "Variant/family consistency: OK"
    )

else:

    print(
        "WARNING: Some variants belong to "
        "multiple families!"
    )

    for variant, families in (
        inconsistent_variants[:20]
    ):

        print(
            f"Variant {variant}: "
            f"families = {families}"
        )


# ============================================================
# FAMILY × VARIANT TABLE
# ============================================================

print()
print("=" * 70)
print("FAMILY → VARIANT SUMMARY")
print("=" * 70)


for family in unique_families:

    family_mask = (
        family_ids == family
    )

    variants_in_family = np.unique(
        variant_ids[family_mask]
    )


    print()
    print(
        f"Family {family}: "
        f"{family_mask.sum()} APKs, "
        f"{len(variants_in_family)} variants"
    )


    for variant in variants_in_family:

        count = np.sum(
            (
                family_ids == family
            )
            &
            (
                variant_ids == variant
            )
        )

        print(
            f"    Variant {variant:3d}"
            f" : {count:4d} APKs"
        )


# ============================================================
# VARIANT SIZE CATEGORIES
# ============================================================

print()
print("=" * 70)
print("VARIANT SIZE CATEGORIES")
print("=" * 70)


categories = {
    "1": 0,
    "2-5": 0,
    "6-10": 0,
    "11-20": 0,
    "21-50": 0,
    "51-100": 0,
    "101+": 0
}


for count in variant_counts:

    if count == 1:

        categories["1"] += 1

    elif count <= 5:

        categories["2-5"] += 1

    elif count <= 10:

        categories["6-10"] += 1

    elif count <= 20:

        categories["11-20"] += 1

    elif count <= 50:

        categories["21-50"] += 1

    elif count <= 100:

        categories["51-100"] += 1

    else:

        categories["101+"] += 1


for category, count in categories.items():

    print(
        f"{category:8s} : "
        f"{count:4d} variants"
    )


# ============================================================
# BUILD CLEAN CONDITIONING CSV
# ============================================================

print()
print("=" * 70)
print("CREATING GAN CONDITIONING DATA")
print("=" * 70)


# This CSV contains one row per latent vector.
#
# latent_index
# family_id
# variant_id
# latent_0 ... latent_63

fieldnames = [
    "latent_index",
    "family_id",
    "variant_id"
]


fieldnames += [
    f"latent_{i}"
    for i in range(64)
]


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        fieldnames
    )


    for i in range(
        num_samples
    ):

        row = [
            i,
            int(family_ids[i]),
            int(variant_ids[i])
        ]


        row.extend(
            latent_vectors[i].tolist()
        )


        writer.writerow(
            row
        )


print(
    f"Created:\n{OUTPUT_FILE}"
)


# ============================================================
# FINAL CHECK
# ============================================================

print()
print("=" * 70)
print("FINAL CHECK")
print("=" * 70)


print(
    f"Total samples       : {num_samples}"
)

print(
    f"Latent dimensions   : "
    f"{latent_vectors.shape[1]}"
)

print(
    f"Families            : "
    f"{len(unique_families)}"
)

print(
    f"Variants            : "
    f"{len(unique_variants)}"
)

print(
    f"Conditioning rows   : "
    f"{num_samples}"
)

print()
print(
    "Family IDs aligned  : YES"
)

print(
    "Variant IDs aligned : YES"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)