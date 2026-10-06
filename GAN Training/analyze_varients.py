import os
import csv
from collections import Counter, defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

METADATA_FILE = os.path.join(
    BASE_DIR,
    "metadata.csv"
)

REPORT_FILE = os.path.join(
    BASE_DIR,
    "variant_analysis.txt"
)

VARIANT_FILE = os.path.join(
    BASE_DIR,
    "variant_statistics.csv"
)


# ============================================================
# FAMILY ORDER
# ============================================================

FAMILIES = [
    "BaseBridge",
    "DroidKungFu",
    "FakeInstaller",
    "GinMaster",
    "Opfake",
    "Plankton"
]


# ============================================================
# LOAD METADATA
# ============================================================

print("=" * 70)
print("VARIANT DATASET ANALYSIS")
print("=" * 70)


if not os.path.isfile(METADATA_FILE):

    raise FileNotFoundError(
        f"metadata.csv not found:\n{METADATA_FILE}"
    )


with open(
    METADATA_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)

    rows = list(reader)


print()
print(
    f"Total APKs: {len(rows)}"
)


# ============================================================
# COUNT FAMILIES
# ============================================================

family_counts = Counter()

family_variant_counts = defaultdict(Counter)

variant_counts = Counter()

unlabeled_family_counts = Counter()


for row in rows:

    family = row.get(
        "family",
        ""
    ).strip()

    variant = row.get(
        "variant",
        ""
    ).strip()


    family_counts[family] += 1


    if variant:

        family_variant_counts[
            family
        ][variant] += 1

        variant_counts[
            (family, variant)
        ] += 1

    else:

        unlabeled_family_counts[
            family
        ] += 1


# ============================================================
# BASIC FAMILY SUMMARY
# ============================================================

print()
print("=" * 70)
print("FAMILY SUMMARY")
print("=" * 70)

print(
    f"{'Family':20s}"
    f"{'APKs':>8s}"
    f"{'Variants':>10s}"
    f"{'No Variant':>12s}"
)


print("-" * 55)


for family in FAMILIES:

    print(
        f"{family:20s}"
        f"{family_counts[family]:8d}"
        f"{len(family_variant_counts[family]):10d}"
        f"{unlabeled_family_counts[family]:12d}"
    )


print("-" * 55)

print(
    f"{'TOTAL':20s}"
    f"{sum(family_counts.values()):8d}"
    f"{len(variant_counts):10d}"
    f"{sum(unlabeled_family_counts.values()):12d}"
)


# ============================================================
# VARIANT SIZE STATISTICS
# ============================================================

variant_sizes = list(
    variant_counts.values()
)


print()
print("=" * 70)
print("VARIANT SIZE STATISTICS")
print("=" * 70)


if variant_sizes:

    print(
        f"Total variants : "
        f"{len(variant_sizes)}"
    )

    print(
        f"Smallest       : "
        f"{min(variant_sizes)} APK"
    )

    print(
        f"Largest        : "
        f"{max(variant_sizes)} APKs"
    )

    print(
        f"Average        : "
        f"{sum(variant_sizes) / len(variant_sizes):.2f} APKs"
    )

    sorted_sizes = sorted(
        variant_sizes
    )

    median = sorted_sizes[
        len(sorted_sizes) // 2
    ]

    if len(sorted_sizes) % 2 == 0:

        median = (
            sorted_sizes[
                len(sorted_sizes) // 2 - 1
            ]
            +
            sorted_sizes[
                len(sorted_sizes) // 2
            ]
        ) / 2


    print(
        f"Median         : "
        f"{median:.2f} APKs"
    )


# ============================================================
# SIZE DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("VARIANT SIZE DISTRIBUTION")
print("=" * 70)


ranges = [
    ("1 APK", 1, 1),
    ("2 APKs", 2, 2),
    ("3 APKs", 3, 3),
    ("4-5 APKs", 4, 5),
    ("6-10 APKs", 6, 10),
    ("11-20 APKs", 11, 20),
    ("21-50 APKs", 21, 50),
    ("51-100 APKs", 51, 100),
    ("101+ APKs", 101, 10**9),
]


for label, low, high in ranges:

    count = sum(
        1
        for size in variant_sizes
        if low <= size <= high
    )


    apk_count = sum(
        size
        for size in variant_sizes
        if low <= size <= high
    )


    print(
        f"{label:15s}: "
        f"{count:4d} variants, "
        f"{apk_count:5d} APKs"
    )


# ============================================================
# VERY SMALL VARIANTS
# ============================================================

print()
print("=" * 70)
print("VARIANTS WITH FEWEST SAMPLES")
print("=" * 70)


smallest = sorted(
    variant_counts.items(),
    key=lambda x: (
        x[1],
        x[0][0],
        x[0][1]
    )
)


for (family, variant), count in smallest[:50]:

    print(
        f"{family:20s} | "
        f"{variant:25s} | "
        f"{count:4d} APKs"
    )


# ============================================================
# LARGEST VARIANTS
# ============================================================

print()
print("=" * 70)
print("LARGEST VARIANTS")
print("=" * 70)


largest = sorted(
    variant_counts.items(),
    key=lambda x: (
        -x[1],
        x[0][0],
        x[0][1]
    )
)


for (family, variant), count in largest[:50]:

    print(
        f"{family:20s} | "
        f"{variant:25s} | "
        f"{count:4d} APKs"
    )


# ============================================================
# PER-FAMILY VARIANT DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("VARIANTS PER FAMILY")
print("=" * 70)


for family in FAMILIES:

    print()
    print(
        f"{family}"
    )

    print(
        "-" * len(family)
    )


    variants = sorted(
        family_variant_counts[family].items(),
        key=lambda x: (
            -x[1],
            x[0]
        )
    )


    for variant, count in variants:

        print(
            f"{variant:25s}: "
            f"{count:4d}"
        )


# ============================================================
# WRITE VARIANT STATISTICS CSV
# ============================================================

with open(
    VARIANT_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "family",
            "variant",
            "apk_count"
        ]
    )


    for (
        family,
        variant
    ), count in sorted(
        variant_counts.items()
    ):

        writer.writerow(
            [
                family,
                variant,
                count
            ]
        )


# ============================================================
# WRITE FULL TEXT REPORT
# ============================================================

# Re-run the important information into a clean report
# file without requiring the user to copy the terminal.

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "VARIANT DATASET ANALYSIS\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )


    f.write(
        f"Total APKs: {len(rows)}\n"
    )

    f.write(
        f"APKs with variants: "
        f"{sum(variant_counts.values())}\n"
    )

    f.write(
        f"APKs without variants: "
        f"{sum(unlabeled_family_counts.values())}\n"
    )

    f.write(
        f"Total family/variant combinations: "
        f"{len(variant_counts)}\n\n"
    )


    f.write(
        "FAMILY SUMMARY\n"
    )

    f.write(
        "-" * 70 + "\n"
    )


    for family in FAMILIES:

        f.write(
            f"{family:20s} "
            f"APKs={family_counts[family]:4d} "
            f"Variants={len(family_variant_counts[family]):4d} "
            f"Unlabeled={unlabeled_family_counts[family]:4d}\n"
        )


    f.write(
        "\n"
    )


    f.write(
        "VARIANT SIZE DISTRIBUTION\n"
    )

    f.write(
        "-" * 70 + "\n"
    )


    for label, low, high in ranges:

        count = sum(
            1
            for size in variant_sizes
            if low <= size <= high
        )

        apk_count = sum(
            size
            for size in variant_sizes
            if low <= size <= high
        )


        f.write(
            f"{label:15s}: "
            f"{count:4d} variants, "
            f"{apk_count:5d} APKs\n"
        )


    f.write(
        "\n"
    )


    f.write(
        "ALL VARIANTS\n"
    )

    f.write(
        "-" * 70 + "\n"
    )


    for family in FAMILIES:

        f.write(
            f"\n{family}\n"
        )


        variants = sorted(
            family_variant_counts[family].items(),
            key=lambda x: (
                -x[1],
                x[0]
            )
        )


        for variant, count in variants:

            f.write(
                f"  {variant:25s}: "
                f"{count:4d}\n"
            )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("FILES CREATED")
print("=" * 70)

print(
    f"Full report      : {REPORT_FILE}"
)

print(
    f"Variant CSV      : {VARIANT_FILE}"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)