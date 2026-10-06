import os
import csv
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

FEATURES_DIR = os.path.join(
    BASE_DIR,
    "features"
)

CLUSTERS_DIR = os.path.join(
    BASE_DIR,
    "clusters"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "metadata.csv"
)


# ============================================================
# FAMILY CONFIGURATION
# ============================================================

FAMILIES = {
    "BaseBridge": "clusters_bb",
    "DroidKungFu": "clusters_dkf",
    "FakeInstaller": "clusters_fi",
    "GinMaster": "clusters_gm",
    "Opfake": "clusters_of",
    "Plankton": "clusters_plk",
}


# ============================================================
# NORMALIZE FILE NAME
# ============================================================

def normalize_name(name):

    name = str(name).strip()

    # Remove quotes
    name = name.strip('"')
    name = name.strip("'")

    # Handle paths
    name = name.replace("\\", "/")

    # Get filename only
    name = os.path.basename(name)

    # Cluster files may contain .apk
    if name.lower().endswith(".apk"):
        name = name[:-4]

    return name.strip()


# ============================================================
# START
# ============================================================

print("=" * 70)
print("BUILDING CLEAN DATASET METADATA")
print("=" * 70)

print()
print("Features directory:")
print(FEATURES_DIR)

print()
print("Clusters directory:")
print(CLUSTERS_DIR)


# ============================================================
# CHECK DIRECTORIES
# ============================================================

if not os.path.isdir(FEATURES_DIR):
    raise FileNotFoundError(
        f"Features directory not found:\n{FEATURES_DIR}"
    )

if not os.path.isdir(CLUSTERS_DIR):
    raise FileNotFoundError(
        f"Clusters directory not found:\n{CLUSTERS_DIR}"
    )


# ============================================================
# STEP 1: SCAN CURRENT FEATURE FILES
# ============================================================

print()
print("=" * 70)
print("SCANNING CURRENT FEATURE FILES")
print("=" * 70)


feature_lookup = {}

family_counts = defaultdict(int)

duplicate_features = []


for family in FAMILIES:

    family_dir = os.path.join(
        FEATURES_DIR,
        family
    )

    print()
    print(f"Family: {family}")

    if not os.path.isdir(family_dir):

        print(
            f"  WARNING: folder not found"
        )

        continue


    files = []

    for filename in os.listdir(family_dir):

        full_path = os.path.join(
            family_dir,
            filename
        )

        if os.path.isfile(full_path):

            files.append(filename)


    files.sort()

    print(
        f"  Feature files: {len(files)}"
    )


    for filename in files:

        apk = normalize_name(filename)

        if not apk:
            continue

        if apk in feature_lookup:

            duplicate_features.append(
                (
                    apk,
                    feature_lookup[apk]["family"],
                    family
                )
            )

        else:

            feature_lookup[apk] = {
                "family": family,
                "feature_file": filename
            }

            family_counts[family] += 1


# ============================================================
# FEATURE SUMMARY
# ============================================================

print()
print("=" * 70)
print("CURRENT DATASET")
print("=" * 70)

print(
    f"Total current APKs: "
    f"{len(feature_lookup)}"
)

for family in FAMILIES:

    print(
        f"{family:20s}: "
        f"{family_counts[family]}"
    )


# ============================================================
# DUPLICATE FEATURE CHECK
# ============================================================

print()
print("=" * 70)
print("DUPLICATE FEATURE CHECK")
print("=" * 70)

if duplicate_features:

    print(
        f"WARNING: {len(duplicate_features)} "
        f"duplicate APK names found."
    )

    for item in duplicate_features[:20]:

        print(
            f"  {item[0]} : "
            f"{item[1]} / {item[2]}"
        )

else:

    print(
        "OK - no duplicate APK names."
    )


# ============================================================
# STEP 2: READ CLUSTER FILES
# ============================================================

print()
print("=" * 70)
print("READING VARIANT CLUSTERS")
print("=" * 70)


variant_lookup = {}

cluster_counts = defaultdict(int)

duplicate_clusters = []


for family, cluster_folder in FAMILIES.items():

    family_cluster_dir = os.path.join(
        CLUSTERS_DIR,
        cluster_folder
    )

    print()
    print(f"Family: {family}")

    if not os.path.isdir(
        family_cluster_dir
    ):

        print(
            "  WARNING: cluster folder not found"
        )

        continue


    cluster_files = sorted(
        [
            f
            for f in os.listdir(
                family_cluster_dir
            )
            if os.path.isfile(
                os.path.join(
                    family_cluster_dir,
                    f
                )
            )
            and f.lower().endswith(".txt")
        ]
    )


    print(
        f"  Variant files: "
        f"{len(cluster_files)}"
    )


    for cluster_file in cluster_files:

        cluster_path = os.path.join(
            family_cluster_dir,
            cluster_file
        )

        variant = os.path.splitext(
            cluster_file
        )[0]


        with open(
            cluster_path,
            "r",
            encoding="utf-8-sig",
            errors="ignore"
        ) as f:

            names = []

            for line in f:

                apk = normalize_name(
                    line
                )

                if apk:
                    names.append(apk)


        # Remove duplicate lines
        names = list(
            dict.fromkeys(names)
        )


        cluster_counts[
            (family, variant)
        ] = len(names)


        print(
            f"    {variant:20s}: "
            f"{len(names):4d}"
        )


        for apk in names:

            if apk in variant_lookup:

                previous = variant_lookup[
                    apk
                ]

                duplicate_clusters.append(
                    (
                        apk,
                        previous["family"],
                        previous["variant"],
                        family,
                        variant
                    )
                )

            else:

                variant_lookup[apk] = {
                    "family": family,
                    "variant": variant
                }


# ============================================================
# STEP 3: MATCH FEATURES TO CLUSTERS
# ============================================================

print()
print("=" * 70)
print("MATCHING FEATURES WITH VARIANTS")
print("=" * 70)


matched = []
unmatched = []


for apk, feature_info in feature_lookup.items():

    if apk in variant_lookup:

        variant_info = variant_lookup[
            apk
        ]

        # Make sure family agrees
        if (
            feature_info["family"]
            !=
            variant_info["family"]
        ):

            print()
            print(
                "WARNING: FAMILY MISMATCH"
            )

            print(
                f"APK      : {apk}"
            )

            print(
                f"Features : "
                f"{feature_info['family']}"
            )

            print(
                f"Cluster  : "
                f"{variant_info['family']}"
            )

        matched.append(
            {
                "filename": apk,
                "family": feature_info["family"],
                "variant": variant_info["variant"],
                "feature_file": feature_info["feature_file"]
            }
        )

    else:

        unmatched.append(
            {
                "filename": apk,
                "family": feature_info["family"],
                "variant": "",
                "feature_file": feature_info["feature_file"]
            }
        )


# ============================================================
# CLUSTERS NOT IN CURRENT FEATURES
# ============================================================

cluster_not_in_features = []


for apk, variant_info in variant_lookup.items():

    if apk not in feature_lookup:

        cluster_not_in_features.append(
            {
                "filename": apk,
                "family": variant_info["family"],
                "variant": variant_info["variant"]
            }
        )


# ============================================================
# MATCH SUMMARY
# ============================================================

print()
print("=" * 70)
print("MATCH SUMMARY")
print("=" * 70)

print(
    f"Current feature APKs       : "
    f"{len(feature_lookup)}"
)

print(
    f"Cluster APKs               : "
    f"{len(variant_lookup)}"
)

print(
    f"Successfully matched       : "
    f"{len(matched)}"
)

print(
    f"Current APKs without variant: "
    f"{len(unmatched)}"
)

print(
    f"Cluster APKs not in features: "
    f"{len(cluster_not_in_features)}"
)

print(
    f"Duplicate cluster assignments: "
    f"{len(duplicate_clusters)}"
)


# ============================================================
# UNMATCHED BY FAMILY
# ============================================================

print()
print("=" * 70)
print("UNMATCHED CURRENT APKs BY FAMILY")
print("=" * 70)


unmatched_by_family = defaultdict(int)


for row in unmatched:

    unmatched_by_family[
        row["family"]
    ] += 1


for family in FAMILIES:

    print(
        f"{family:20s}: "
        f"{unmatched_by_family[family]}"
    )


# ============================================================
# STEP 4: WRITE METADATA
# ============================================================

print()
print("=" * 70)
print("WRITING METADATA")
print("=" * 70)


# We include all CURRENT feature APKs.
# Unmatched variants are left blank.

fieldnames = [
    "filename",
    "family",
    "variant",
    "feature_file"
]


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for row in matched:

        writer.writerow(row)


    for row in unmatched:

        writer.writerow(row)


print()
print(
    f"Created:\n{OUTPUT_FILE}"
)


# ============================================================
# FINAL DATASET SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL DATASET SUMMARY")
print("=" * 70)

print(
    f"Total current APKs : "
    f"{len(feature_lookup)}"
)

print(
    f"With variant       : "
    f"{len(matched)}"
)

print(
    f"Without variant    : "
    f"{len(unmatched)}"
)


# ============================================================
# VARIANT COUNTS
# ============================================================

print()
print("=" * 70)
print("VARIANT COUNTS")
print("=" * 70)


variant_summary = defaultdict(int)


for row in matched:

    key = (
        row["family"],
        row["variant"]
    )

    variant_summary[key] += 1


for family in FAMILIES:

    print()
    print(f"{family}:")

    family_variants = sorted(
        [
            (variant, count)
            for (
                fam,
                variant
            ), count
            in variant_summary.items()
            if fam == family
        ]
    )

    # for variant, count in family_variants:

    #     print(
    #         f"  {variant:20s}: "
    #         f"{count:4d}"
    #     )


print()
print("=" * 70)
print("DONE")
print("=" * 70)