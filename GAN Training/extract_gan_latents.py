import os
import csv
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import load_npz


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

MODEL_FILE = os.path.join(
    BASE_DIR,"autoencoder",
    "malware_autoencoder_best.pth"
)

GAN_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset"
)

MATRIX_FILE = os.path.join(
    GAN_DIR,
    "gan_drebin_matrix.npz"
)

FAMILY_IDS_FILE = os.path.join(
    GAN_DIR,
    "family_ids.npy"
)

VARIANT_IDS_FILE = os.path.join(
    GAN_DIR,
    "variant_ids.npy"
)

OUTPUT_LATENT_FILE = os.path.join(
    GAN_DIR,
    "latent_vectors.npy"
)

OUTPUT_METADATA_FILE = os.path.join(
    GAN_DIR,
    "latent_metadata.csv"
)


# ============================================================
# MODEL SETTINGS
# ============================================================

INPUT_DIM = 7942
LATENT_DIM = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# AUTOENCODER DEFINITION
# ============================================================

class Autoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        latent_dim
    ):

        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),

            nn.Linear(1024, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, latent_dim)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),

            nn.Linear(512, 1024),
            nn.ReLU(),

            nn.Linear(1024, input_dim)
        )


    def encode(self, x):

        return self.encoder(x)


    def decode(self, z):

        return self.decoder(z)


    def forward(self, x):

        z = self.encode(x)

        reconstruction = self.decode(z)

        return reconstruction, z


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("EXTRACTING GAN LATENT VECTORS")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

required_files = [
    MODEL_FILE,
    MATRIX_FILE,
    FAMILY_IDS_FILE,
    VARIANT_IDS_FILE
]


for file in required_files:

    if not os.path.isfile(file):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{file}"
        )


# ============================================================
# LOAD MATRIX
# ============================================================

print()
print("=" * 70)
print("LOADING GAN DATASET")
print("=" * 70)


X_sparse = load_npz(
    MATRIX_FILE
)

print(
    f"GAN matrix shape : {X_sparse.shape}"
)

print(
    f"Non-zero entries : {X_sparse.nnz}"
)


# ============================================================
# LOAD CONDITIONS
# ============================================================

family_ids = np.load(
    FAMILY_IDS_FILE
)

variant_ids = np.load(
    VARIANT_IDS_FILE
)


print(
    f"Family IDs       : {family_ids.shape}"
)

print(
    f"Variant IDs      : {variant_ids.shape}"
)


# ============================================================
# CHECK ALIGNMENT
# ============================================================

if X_sparse.shape[0] != len(family_ids):

    raise ValueError(
        "Number of matrix rows does not match family IDs."
    )


if X_sparse.shape[0] != len(variant_ids):

    raise ValueError(
        "Number of matrix rows does not match variant IDs."
    )


print(
    "Dataset alignment: OK"
)


# ============================================================
# CHECK INPUT DIMENSION
# ============================================================

if X_sparse.shape[1] != INPUT_DIM:

    raise ValueError(
        "\nInput dimension mismatch!\n"
        f"Expected: {INPUT_DIM}\n"
        f"Found   : {X_sparse.shape[1]}\n"
        "\n"
        "The autoencoder and GAN matrix must use "
        "the same feature vocabulary."
    )


# ============================================================
# LOAD AUTOENCODER
# ============================================================

print()
print("=" * 70)
print("LOADING AUTOENCODER")
print("=" * 70)


model = Autoencoder(
    input_dim=INPUT_DIM,
    latent_dim=LATENT_DIM
)


checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)


# ------------------------------------------------------------
# Handle different checkpoint formats
# ------------------------------------------------------------

if isinstance(
    checkpoint,
    dict
):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        # Assume the checkpoint itself is the state dict
        state_dict = checkpoint

else:

    state_dict = checkpoint


model.load_state_dict(
    state_dict
)


model.to(
    DEVICE
)

model.eval()


print(
    f"Model loaded: {MODEL_FILE}"
)

print(
    f"Device       : {DEVICE}"
)

print(
    f"Input dim    : {INPUT_DIM}"
)

print(
    f"Latent dim   : {LATENT_DIM}"
)


# ============================================================
# EXTRACT LATENTS
# ============================================================

print()
print("=" * 70)
print("EXTRACTING 64-D LATENT VECTORS")
print("=" * 70)


num_samples = X_sparse.shape[0]

BATCH_SIZE = 64


latent_vectors = np.zeros(
    (
        num_samples,
        LATENT_DIM
    ),
    dtype=np.float32
)


with torch.no_grad():

    for start in range(
        0,
        num_samples,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            num_samples
        )


        # Convert only the current batch
        # from sparse -> dense.
        #
        # This avoids unnecessarily converting
        # the entire 1839 x 7942 matrix at once.

        batch = X_sparse[
            start:end
        ].toarray().astype(
            np.float32
        )


        batch_tensor = torch.from_numpy(
            batch
        ).to(
            DEVICE
        )


        z = model.encode(
            batch_tensor
        )


        latent_vectors[
            start:end
        ] = z.cpu().numpy()


        processed = end

        print(
            f"Processed "
            f"{processed:4d} / "
            f"{num_samples}"
        )


# ============================================================
# CHECK LATENTS
# ============================================================

print()
print("=" * 70)
print("CHECKING LATENT VECTORS")
print("=" * 70)


print(
    f"Latent shape : {latent_vectors.shape}"
)

print(
    f"Min value    : {latent_vectors.min():.6f}"
)

print(
    f"Max value    : {latent_vectors.max():.6f}"
)

print(
    f"Mean value   : {latent_vectors.mean():.6f}"
)

print(
    f"Std value    : {latent_vectors.std():.6f}"
)


# Check for NaN
if np.isnan(
    latent_vectors
).any():

    raise ValueError(
        "Latent vectors contain NaN values!"
    )


# Check for infinity
if np.isinf(
    latent_vectors
).any():

    raise ValueError(
        "Latent vectors contain infinite values!"
    )


print(
    "Latent vector validation: OK"
)


# ============================================================
# SAVE LATENTS
# ============================================================

print()
print("=" * 70)
print("SAVING LATENT VECTORS")
print("=" * 70)


np.save(
    OUTPUT_LATENT_FILE,
    latent_vectors
)


print(
    f"Saved:\n{OUTPUT_LATENT_FILE}"
)


# ============================================================
# LOAD ORIGINAL GAN METADATA
# ============================================================

GAN_METADATA_FILE = os.path.join(
    GAN_DIR,
    "gan_metadata.csv"
)


if os.path.isfile(
    GAN_METADATA_FILE
):

    print()
    print(
        "Creating latent metadata..."
    )


    with open(
        GAN_METADATA_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(
            f
        )

        metadata = list(
            reader
        )


    if len(metadata) != num_samples:

        raise ValueError(
            "gan_metadata.csv row count does not "
            "match latent vectors."
        )


    # --------------------------------------------------------
    # Add latent row index
    # --------------------------------------------------------

    fieldnames = list(
        metadata[0].keys()
    )

    fieldnames.append(
        "latent_index"
    )


    with open(
        OUTPUT_METADATA_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()


        for i, row in enumerate(
            metadata
        ):

            output_row = dict(
                row
            )

            output_row[
                "latent_index"
            ] = i

            writer.writerow(
                output_row
            )


    print(
        f"Saved:\n{OUTPUT_METADATA_FILE}"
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


for family_id, count in zip(
    unique_families,
    family_counts
):

    print(
        f"Family ID {family_id:2d}: "
        f"{count:4d} APKs"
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


print()
print(
    "Variant sizes:"
)


print(
    f"Minimum: {variant_counts.min()}"
)

print(
    f"Maximum: {variant_counts.max()}"
)

print(
    f"Mean   : {variant_counts.mean():.2f}"
)

print(
    f"Median : {np.median(variant_counts):.2f}"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL SUMMARY")
print("=" * 70)


print(
    f"Samples           : {num_samples}"
)

print(
    f"Drebin dimensions : {X_sparse.shape[1]}"
)

print(
    f"Latent dimensions : {LATENT_DIM}"
)

print(
    f"Families          : {len(unique_families)}"
)

print(
    f"Variants          : {len(unique_variants)}"
)

print()
print(
    "Files created:"
)

print(
    f"  {OUTPUT_LATENT_FILE}"
)

if os.path.isfile(
    OUTPUT_METADATA_FILE
):

    print(
        f"  {OUTPUT_METADATA_FILE}"
    )


print()
print("=" * 70)
print("DONE")
print("=" * 70)