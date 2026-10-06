import os
import csv
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

GAN_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset"
)

MODEL_FILE = os.path.join(
    GAN_DIR,
    "cgan",
    "conditional_gan_best.pth"
)

OUTPUT_DIR = os.path.join(
    GAN_DIR,
    "generated"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ------------------------------------------------------------
# Generation settings
# ------------------------------------------------------------

NOISE_DIM = 64

LATENT_DIM = 64

# Change these when you want to generate for another
# family/variant.
#
# Example:
# FAMILY_ID = 0
# VARIANT_ID = 0

FAMILY_ID = 0

VARIANT_ID = 0

# Number of new latent samples
NUM_SAMPLES = 100


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("GENERATING CONDITIONAL GAN LATENT VECTORS")
print("=" * 70)


print()
print("Device       :", DEVICE)

print("Family ID    :", FAMILY_ID)

print("Variant ID   :", VARIANT_ID)

print("Samples      :", NUM_SAMPLES)


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.isfile(MODEL_FILE):

    raise FileNotFoundError(
        f"\nGAN model not found:\n{MODEL_FILE}\n\n"
        "Train the conditional GAN first."
    )


# ============================================================
# GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(
        self,
        noise_dim,
        family_count,
        variant_count,
        embed_dim,
        hidden_dim,
        output_dim
    ):

        super().__init__()


        self.family_embedding = nn.Embedding(
            family_count,
            embed_dim
        )


        self.variant_embedding = nn.Embedding(
            variant_count,
            embed_dim
        )


        input_dim = (
            noise_dim
            + embed_dim
            + embed_dim
        )


        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.BatchNorm1d(
                hidden_dim
            ),

            nn.ReLU()
            ,

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.BatchNorm1d(
                hidden_dim
            ),

            nn.ReLU()
            ,

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.ReLU()
            ,

            nn.Linear(
                hidden_dim,
                output_dim
            )
        )


    def forward(
        self,
        noise,
        families,
        variants
    ):

        family_condition = (
            self.family_embedding(
                families
            )
        )


        variant_condition = (
            self.variant_embedding(
                variants
            )
        )


        combined = torch.cat(
            [
                noise,
                family_condition,
                variant_condition
            ],
            dim=1
        )


        return self.network(
            combined
        )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING GAN")
print("=" * 70)


checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE
)


family_count = checkpoint.get(
    "family_count",
    6
)

variant_count = checkpoint.get(
    "variant_count",
    75
)

embed_dim = checkpoint.get(
    "embed_dim",
    16
)

hidden_dim = checkpoint.get(
    "hidden_dim",
    128
)

latent_dim = checkpoint.get(
    "latent_dim",
    64
)

noise_dim = checkpoint.get(
    "noise_dim",
    64
)


if FAMILY_ID < 0 or FAMILY_ID >= family_count:

    raise ValueError(
        f"Invalid family ID {FAMILY_ID}. "
        f"Valid range: 0-{family_count - 1}"
    )


if VARIANT_ID < 0 or VARIANT_ID >= variant_count:

    raise ValueError(
        f"Invalid variant ID {VARIANT_ID}. "
        f"Valid range: 0-{variant_count - 1}"
    )


generator = Generator(
    noise_dim=noise_dim,
    family_count=family_count,
    variant_count=variant_count,
    embed_dim=embed_dim,
    hidden_dim=hidden_dim,
    output_dim=latent_dim
).to(DEVICE)


generator.load_state_dict(
    checkpoint[
        "generator_state_dict"
    ]
)


generator.eval()


print(
    "Model loaded successfully."
)

print(
    "Latent dimension:",
    latent_dim
)

print(
    "Families:",
    family_count
)

print(
    "Variants:",
    variant_count
)

print(
    "Training epoch:",
    checkpoint.get(
        "epoch",
        "unknown"
    )
)


# ============================================================
# GENERATE
# ============================================================

print()
print("=" * 70)
print("GENERATING LATENT VECTORS")
print("=" * 70)


with torch.no_grad():

    noise = torch.randn(
        NUM_SAMPLES,
        noise_dim,
        device=DEVICE
    )


    families = torch.full(
        (
            NUM_SAMPLES,
        ),
        FAMILY_ID,
        dtype=torch.long,
        device=DEVICE
    )


    variants = torch.full(
        (
            NUM_SAMPLES,
        ),
        VARIANT_ID,
        dtype=torch.long,
        device=DEVICE
    )


    generated = generator(
        noise,
        families,
        variants
    )


generated = (
    generated
    .cpu()
    .numpy()
    .astype(
        np.float32
    )
)


# ============================================================
# VALIDATE
# ============================================================

print()
print("=" * 70)
print("VALIDATING GENERATED VECTORS")
print("=" * 70)


print(
    "Shape:",
    generated.shape
)

print(
    "Min  :",
    generated.min()
)

print(
    "Max  :",
    generated.max()
)

print(
    "Mean :",
    generated.mean()
)

print(
    "Std  :",
    generated.std()
)


if np.isnan(
    generated
).any():

    raise ValueError(
        "Generated vectors contain NaN values."
    )


if np.isinf(
    generated
).any():

    raise ValueError(
        "Generated vectors contain infinite values."
    )


print(
    "Validation: OK"
)


# ============================================================
# SAVE NPY
# ============================================================

npy_file = os.path.join(
    OUTPUT_DIR,
    f"family_{FAMILY_ID}_variant_{VARIANT_ID}_latent.npy"
)


np.save(
    npy_file,
    generated
)


# ============================================================
# SAVE CSV
# ============================================================

csv_file = os.path.join(
    OUTPUT_DIR,
    f"family_{FAMILY_ID}_variant_{VARIANT_ID}_latent.csv"
)


with open(
    csv_file,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(
        f
    )


    header = [
        "sample_index",
        "family_id",
        "variant_id"
    ]


    header.extend(
        [
            f"latent_{i}"
            for i in range(
                latent_dim
            )
        ]
    )


    writer.writerow(
        header
    )


    for i in range(
        NUM_SAMPLES
    ):

        row = [
            i,
            FAMILY_ID,
            VARIANT_ID
        ]


        row.extend(
            generated[i].tolist()
        )


        writer.writerow(
            row
        )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("GENERATION COMPLETE")
print("=" * 70)


print()
print(
    "Family ID:",
    FAMILY_ID
)

print(
    "Variant ID:",
    VARIANT_ID
)

print(
    "Generated samples:",
    NUM_SAMPLES
)

print(
    "Latent dimensions:",
    latent_dim
)

print()
print(
    "Saved:"
)

print(
    npy_file
)

print(
    csv_file
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)