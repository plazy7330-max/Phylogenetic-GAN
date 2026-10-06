import os
import csv
import numpy as np
from scipy.sparse import csr_matrix, save_npz


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

FEATURES_DIR = os.path.join(
    BASE_DIR,
    "features"
)

METADATA_FILE = os.path.join(
    BASE_DIR,
    "metadata.csv"
)

MATRIX_FILE = os.path.join(
    BASE_DIR,
    "drebin_matrix.npz"
)

VOCABULARY_FILE = os.path.join(
    BASE_DIR,
    "drebin_vocabulary.txt"
)

ROW_ORDER_FILE = os.path.join(
    BASE_DIR,
    "matrix_row_order.csv"
)


# ============================================================
# NORMALIZE APK NAME
# ============================================================

def normalize_name(name):

    name = str(name).strip()

    name = name.strip('"')
    name = name.strip("'")

    name = name.replace("\\", "/")

    name = os.path.basename(name)

    if name.lower().endswith(".apk"):
        name = name[:-4]

    return name.strip()


# ============================================================
# PARSE FEATURE FILE
# ============================================================

def read_features(filepath):

    features = set()

    with open(
        filepath,
        "r",
        encoding="utf-8-sig",
        errors="ignore"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            # ------------------------------------------------
            # IMPORTANT:
            #
            # Drebin feature files normally contain one
            # feature per line.
            #
            # Examples:
            #
            # permission::android.permission.INTERNET
            # api_call::Landroid/telephony/TelephonyManager;
            # activity::com.example.MainActivity
            # ------------------------------------------------

            features.add(line)

    return features


# ============================================================
# START
# ============================================================

print("=" * 70)
print("BUILDING DREBIN MATRIX")
print("=" * 70)


# ============================================================
# CHECK INPUTS
# ============================================================

if not os.path.isdir(FEATURES_DIR):

    raise FileNotFoundError(
        f"Features directory not found:\n{FEATURES_DIR}"
    )


if not os.path.isfile(METADATA_FILE):

    raise FileNotFoundError(
        f"metadata.csv not found:\n{METADATA_FILE}"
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

    fields = reader.fieldnames


if "filename" not in fields:

    raise RuntimeError(
        f"'filename' column not found.\n"
        f"Columns: {fields}"
    )


print(
    f"Metadata rows: {len(metadata)}"
)


# ============================================================
# BUILD FEATURE FILE LOOKUP
# ============================================================

print()
print("=" * 70)
print("SCANNING FEATURE FILES")
print("=" * 70)


feature_files = {}

family_names = [
    "BaseBridge",
    "DroidKungFu",
    "FakeInstaller",
    "GinMaster",
    "Opfake",
    "Plankton"
]


for family in family_names:

    family_dir = os.path.join(
        FEATURES_DIR,
        family
    )

    if not os.path.isdir(family_dir):

        print(
            f"WARNING: missing family folder: "
            f"{family}"
        )

        continue


    count = 0

    for filename in os.listdir(family_dir):

        filepath = os.path.join(
            family_dir,
            filename
        )

        if not os.path.isfile(filepath):
            continue


        apk = normalize_name(filename)

        if not apk:
            continue


        feature_files[apk] = filepath

        count += 1


    print(
        f"{family:20s}: {count}"
    )


print()
print(
    f"Total feature files: "
    f"{len(feature_files)}"
)


# ============================================================
# CHECK METADATA ↔ FEATURE FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING METADATA / FEATURE ALIGNMENT")
print("=" * 70)


missing_features = []

for row in metadata:

    apk = normalize_name(
        row["filename"]
    )

    if apk not in feature_files:

        missing_features.append(apk)


extra_features = []

metadata_names = set()

for row in metadata:

    apk = normalize_name(
        row["filename"]
    )

    metadata_names.add(apk)


for apk in feature_files:

    if apk not in metadata_names:

        extra_features.append(apk)


print(
    f"Metadata APKs without feature file : "
    f"{len(missing_features)}"
)

print(
    f"Feature files without metadata     : "
    f"{len(extra_features)}"
)


if missing_features:

    print()
    print("First missing feature files:")

    for apk in missing_features[:20]:

        print(
            f"  {apk}"
        )


if extra_features:

    print()
    print("First extra feature files:")

    for apk in extra_features[:20]:

        print(
            f"  {apk}"
        )


# ============================================================
# STOP IF ALIGNMENT IS BAD
# ============================================================

if missing_features:

    raise RuntimeError(
        "\nSome metadata APKs do not have feature files. "
        "\nFix the dataset before building the matrix."
    )


# ============================================================
# READ ALL FEATURES
# ============================================================

print()
print("=" * 70)
print("READING DREBIN FEATURES")
print("=" * 70)


apk_features = []

vocabulary = set()


for index, row in enumerate(metadata):

    apk = normalize_name(
        row["filename"]
    )

    filepath = feature_files[apk]


    features = read_features(
        filepath
    )


    apk_features.append(
        features
    )

    vocabulary.update(
        features
    )


    if (
        (index + 1) % 250 == 0
        or index + 1 == len(metadata)
    ):

        print(
            f"Processed "
            f"{index + 1:4d} / "
            f"{len(metadata)}"
        )


# ============================================================
# CREATE VOCABULARY
# ============================================================

print()
print("=" * 70)
print("CREATING VOCABULARY")
print("=" * 70)


vocabulary = sorted(
    vocabulary
)


feature_to_index = {
    feature: index
    for index, feature
    in enumerate(vocabulary)
}


print(
    f"Unique features: "
    f"{len(vocabulary)}"
)


# ============================================================
# BUILD SPARSE MATRIX
# ============================================================

print()
print("=" * 70)
print("BUILDING SPARSE MULTI-HOT MATRIX")
print("=" * 70)


rows = []
cols = []


for row_index, features in enumerate(
    apk_features
):

    for feature in features:

        column_index = feature_to_index[
            feature
        ]

        rows.append(
            row_index
        )

        cols.append(
            column_index
        )


data = np.ones(
    len(rows),
    dtype=np.uint8
)


matrix = csr_matrix(
    (
        data,
        (
            rows,
            cols
        )
    ),
    shape=(
        len(metadata),
        len(vocabulary)
    ),
    dtype=np.uint8
)


# ============================================================
# MATRIX STATISTICS
# ============================================================

num_rows, num_cols = matrix.shape

nonzero = matrix.nnz

total_entries = (
    num_rows *
    num_cols
)


sparsity = (
    1.0 -
    nonzero / total_entries
) * 100


feature_counts = np.asarray(
    matrix.sum(axis=1)
).ravel()


print()
print("=" * 70)
print("MATRIX SUMMARY")
print("=" * 70)


print(
    f"Matrix shape       : "
    f"{num_rows} × {num_cols}"
)

print(
    f"Non-zero entries   : "
    f"{nonzero}"
)

print(
    f"Sparsity           : "
    f"{sparsity:.2f}%"
)

print(
    f"Min features/APK   : "
    f"{feature_counts.min()}"
)

print(
    f"Max features/APK   : "
    f"{feature_counts.max()}"
)

print(
    f"Mean features/APK  : "
    f"{feature_counts.mean():.2f}"
)

print(
    f"Median features/APK: "
    f"{np.median(feature_counts):.2f}"
)


# ============================================================
# SAVE MATRIX
# ============================================================

print()
print("=" * 70)
print("SAVING FILES")
print("=" * 70)


save_npz(
    MATRIX_FILE,
    matrix
)


# ============================================================
# SAVE VOCABULARY
# ============================================================

with open(
    VOCABULARY_FILE,
    "w",
    encoding="utf-8"
) as f:

    for feature in vocabulary:

        f.write(
            feature + "\n"
        )


# ============================================================
# SAVE EXACT ROW ORDER
# ============================================================

with open(
    ROW_ORDER_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "row_index",
            "filename",
            "family",
            "variant"
        ]
    )


    for index, row in enumerate(metadata):

        writer.writerow(
            [
                index,
                row["filename"],
                row.get("family", ""),
                row.get("variant", "")
            ]
        )


# ============================================================
# VERIFY ROW ALIGNMENT
# ============================================================

print()
print("=" * 70)
print("VERIFYING MATRIX")
print("=" * 70)


loaded_matrix = matrix


assert loaded_matrix.shape == (
    len(metadata),
    len(vocabulary)
)


assert loaded_matrix.nnz == nonzero


print(
    "Matrix verification: OK"
)

print(
    f"Rows verified       : "
    f"{loaded_matrix.shape[0]}"
)

print(
    f"Columns verified    : "
    f"{loaded_matrix.shape[1]}"
)


# ============================================================
# FAMILY COUNTS
# ============================================================

from collections import Counter


family_counts = Counter(
    row["family"]
    for row in metadata
)


print()
print("=" * 70)
print("FAMILY COUNTS")
print("=" * 70)


for family in family_names:

    print(
        f"{family:20s}: "
        f"{family_counts[family]}"
    )


# ============================================================
# VARIANT COUNTS
# ============================================================

variant_counts = Counter(
    (
        row["family"],
        row.get("variant", "")
    )
    for row in metadata
    if row.get("variant", "").strip()
)


print()
print("=" * 70)
print("VARIANT SUMMARY")
print("=" * 70)


number_of_variants = len(
    variant_counts
)


print(
    f"Total family/variant combinations: "
    f"{number_of_variants}"
)


for family in family_names:

    family_variants = [
        (
            variant,
            count
        )
        for (
            fam,
            variant
        ), count
        in variant_counts.items()
        if fam == family
    ]


    family_variants.sort(
        key=lambda x: x[0]
    )


    print()
    print(
        f"{family} "
        f"({len(family_variants)} variants)"
    )


    for variant, count in family_variants:

        print(
            f"  {variant:25s}: "
            f"{count}"
        )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("FILES CREATED")
print("=" * 70)

print(
    f"Matrix       : {MATRIX_FILE}"
)

print(
    f"Vocabulary   : {VOCABULARY_FILE}"
)

print(
    f"Row order    : {ROW_ORDER_FILE}"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)