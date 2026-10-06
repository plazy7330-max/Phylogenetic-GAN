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
    "variant_size_report.txt"
)

CSV_FILE = os.path.join(
    BASE_DIR,
    "variant_size_statistics.csv"
)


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

print("=" * 75)
print("ANALYZING VARIANT SIZE BY FAMILY")
print("=" * 75)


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


# ============================================================
# COUNT APKs PER FAMILY / VARIANT
# ============================================================

family_variants = defaultdict(Counter)

unlabeled = Counter()

for row in rows:

    family = row.get(
        "family",
        ""
    ).strip()

    variant = row.get(
        "variant",
        ""
    ).strip()


    if not family:
        continue


    if variant:
        family_variants[family][variant] += 1
    else:
        unlabeled[family] += 1


# ============================================================
# SIZE CATEGORY FUNCTION
# ============================================================

def category(count):

    if count == 1:
        return "1 APK"

    elif 2 <= count <= 5:
        return "2-5 APKs"

    elif 6 <= count <= 10:
        return "6-10 APKs"

    elif 11 <= count <= 20:
        return "11-20 APKs"

    elif 21 <= count <= 50:
        return "21-50 APKs"

    elif 51 <= count <= 100:
        return "51-100 APKs"

    else:
        return "101+ APKs"


# ============================================================
# BUILD STATISTICS
# ============================================================

statistics = []

family_category_counts = defaultdict(Counter)
family_category_apks = defaultdict(Counter)


for family in FAMILIES:

    for variant, count in family_variants[family].items():

        cat = category(count)

        family_category_counts[family][cat] += 1

        family_category_apks[family][cat] += count

        statistics.append(
            {
                "family": family,
                "variant": variant,
                "apk_count": count,
                "category": cat
            }
        )


# ============================================================
# PRINT FAMILY TABLE
# ============================================================

categories = [
    "1 APK",
    "2-5 APKs",
    "6-10 APKs",
    "11-20 APKs",
    "21-50 APKs",
    "51-100 APKs",
    "101+ APKs"
]


print()
print("=" * 75)
print("VARIANT DISTRIBUTION BY FAMILY")
print("=" * 75)

header = (
    f"{'Family':20s}"
    f"{'1':>7s}"
    f"{'2-5':>8s}"
    f"{'6-10':>8s}"
    f"{'11-20':>9s}"
    f"{'21-50':>9s}"
    f"{'51-100':>9s}"
    f"{'101+':>8s}"
    f"{'Total':>8s}"
)

print(header)
print("-" * len(header))


for family in FAMILIES:

    counts = family_category_counts[family]

    total = sum(
        counts.values()
    )

    print(
        f"{family:20s}"
        f"{counts['1 APK']:7d}"
        f"{counts['2-5 APKs']:8d}"
        f"{counts['6-10 APKs']:8d}"
        f"{counts['11-20 APKs']:9d}"
        f"{counts['21-50 APKs']:9d}"
        f"{counts['51-100 APKs']:9d}"
        f"{counts['101+ APKs']:8d}"
        f"{total:8d}"
    )


# ============================================================
# APK COUNTS IN EACH CATEGORY
# ============================================================

print()
print("=" * 75)
print("APK COUNTS REPRESENTED BY EACH CATEGORY")
print("=" * 75)

header2 = (
    f"{'Family':20s}"
    f"{'1':>7s}"
    f"{'2-5':>8s}"
    f"{'6-10':>8s}"
    f"{'11-20':>9s}"
    f"{'21-50':>9s}"
    f"{'51-100':>9s}"
    f"{'101+':>8s}"
)

print(header2)
print("-" * len(header2))


for family in FAMILIES:

    counts = family_category_apks[family]

    print(
        f"{family:20s}"
        f"{counts['1 APK']:7d}"
        f"{counts['2-5 APKs']:8d}"
        f"{counts['6-10 APKs']:8d}"
        f"{counts['11-20 APKs']:9d}"
        f"{counts['21-50 APKs']:9d}"
        f"{counts['51-100 APKs']:9d}"
        f"{counts['101+ APKs']:8d}"
    )


# ============================================================
# TOTALS
# ============================================================

total_category_counts = Counter()
total_category_apks = Counter()

for family in FAMILIES:

    total_category_counts.update(
        family_category_counts[family]
    )

    total_category_apks.update(
        family_category_apks[family]
    )


print()
print("=" * 75)
print("OVERALL")
print("=" * 75)

print(
    f"Total variants : "
    f"{sum(total_category_counts.values())}"
)

print(
    f"Total labeled APKs : "
    f"{sum(total_category_apks.values())}"
)

print()

for cat in categories:

    print(
        f"{cat:12s}: "
        f"{total_category_counts[cat]:4d} variants, "
        f"{total_category_apks[cat]:5d} APKs"
    )


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print()
print("=" * 75)
print("THRESHOLD ANALYSIS")
print("=" * 75)

thresholds = [
    2,
    3,
    5,
    6,
    10,
    20,
    50
]


for threshold in thresholds:

    variants_kept = 0
    apks_kept = 0

    variants_removed = 0
    apks_removed = 0

    for family in FAMILIES:

        for variant, count in family_variants[family].items():

            if count >= threshold:

                variants_kept += 1
                apks_kept += count

            else:

                variants_removed += 1
                apks_removed += count


    print(
        f"Threshold >= {threshold:2d}: "
        f"{variants_kept:4d} variants, "
        f"{apks_kept:4d} APKs kept | "
        f"{variants_removed:4d} variants, "
        f"{apks_removed:4d} APKs excluded"
    )


# ============================================================
# SMALLEST VARIANTS
# ============================================================

print()
print("=" * 75)
print("SMALLEST VARIANTS")
print("=" * 75)

all_variants = []

for family in FAMILIES:

    for variant, count in family_variants[family].items():

        all_variants.append(
            (
                count,
                family,
                variant
            )
        )


all_variants.sort()


for count, family, variant in all_variants[:50]:

    print(
        f"{family:20s} | "
        f"{variant:25s} | "
        f"{count:3d} APKs"
    )


# ============================================================
# LARGEST VARIANTS
# ============================================================

print()
print("=" * 75)
print("LARGEST VARIANTS")
print("=" * 75)

for count, family, variant in reversed(
    all_variants[-50:]
):

    print(
        f"{family:20s} | "
        f"{variant:25s} | "
        f"{count:3d} APKs"
    )


# ============================================================
# WRITE CSV
# ============================================================

with open(
    CSV_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "family",
            "variant",
            "apk_count",
            "category"
        ]
    )

    writer.writeheader()

    for row in sorted(
        statistics,
        key=lambda x: (
            x["family"],
            x["apk_count"],
            x["variant"]
        )
    ):

        writer.writerow(row)


# ============================================================
# WRITE REPORT
# ============================================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "VARIANT SIZE ANALYSIS\n"
    )

    f.write(
        "=" * 75 + "\n\n"
    )

    f.write(
        f"Total metadata APKs: {len(rows)}\n"
    )

    f.write(
        f"Total variants: {len(all_variants)}\n"
    )

    f.write(
        f"Labeled APKs: {sum(total_category_apks.values())}\n"
    )

    f.write(
        f"Unlabeled APKs: {sum(unlabeled.values())}\n\n"
    )


    f.write(
        "VARIANT DISTRIBUTION BY FAMILY\n"
    )

    f.write(
        "-" * 75 + "\n"
    )

    f.write(header + "\n")
    f.write("-" * len(header) + "\n")


    for family in FAMILIES:

        counts = family_category_counts[family]

        total = sum(
            counts.values()
        )

        f.write(
            f"{family:20s}"
            f"{counts['1 APK']:7d}"
            f"{counts['2-5 APKs']:8d}"
            f"{counts['6-10 APKs']:8d}"
            f"{counts['11-20 APKs']:9d}"
            f"{counts['21-50 APKs']:9d}"
            f"{counts['51-100 APKs']:9d}"
            f"{counts['101+ APKs']:8d}"
            f"{total:8d}\n"
        )


    f.write(
        "\n\nAPK COUNTS REPRESENTED BY CATEGORY\n"
    )

    f.write(
        "-" * 75 + "\n"
    )

    f.write(header2 + "\n")
    f.write("-" * len(header2) + "\n")


    for family in FAMILIES:

        counts = family_category_apks[family]

        f.write(
            f"{family:20s}"
            f"{counts['1 APK']:7d}"
            f"{counts['2-5 APKs']:8d}"
            f"{counts['6-10 APKs']:8d}"
            f"{counts['11-20 APKs']:9d}"
            f"{counts['21-50 APKs']:9d}"
            f"{counts['51-100 APKs']:9d}"
            f"{counts['101+ APKs']:8d}\n"
        )


    f.write(
        "\n\nTHRESHOLD ANALYSIS\n"
    )

    f.write(
        "-" * 75 + "\n"
    )


    for threshold in thresholds:

        variants_kept = 0
        apks_kept = 0
        variants_removed = 0
        apks_removed = 0


        for family in FAMILIES:

            for variant, count in family_variants[family].items():

                if count >= threshold:

                    variants_kept += 1
                    apks_kept += count

                else:

                    variants_removed += 1
                    apks_removed += count


        f.write(
            f"Threshold >= {threshold:2d}: "
            f"{variants_kept:4d} variants, "
            f"{apks_kept:4d} APKs kept | "
            f"{variants_removed:4d} variants, "
            f"{apks_removed:4d} APKs excluded\n"
        )


    f.write(
        "\n\nALL VARIANTS\n"
    )

    f.write(
        "-" * 75 + "\n"
    )


    for count, family, variant in all_variants:

        f.write(
            f"{family:20s} | "
            f"{variant:25s} | "
            f"{count:3d} APKs\n"
        )


# ============================================================
# DONE
# ============================================================

print()
print("=" * 75)
print("FILES CREATED")
print("=" * 75)

print(
    f"Report : {REPORT_FILE}"
)

print(
    f"CSV    : {CSV_FILE}"
)

print()
print("=" * 75)
print("DONE")
print("=" * 75)