import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

CHECKPOINT = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "conditional_gan_best.pth"
)

LATENT_METADATA = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "latent_metadata.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "generated_all"
)

SAMPLES_PER_VARIANT = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# CONDITIONAL GAN GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(
        self,
        noise_dim,
        family_count,
        variant_count,
        embed_dim,
        hidden_dim,
        latent_dim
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

        self.network = nn.Sequential(
            nn.Linear(
                noise_dim + embed_dim + embed_dim,
                hidden_dim
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),
            nn.LeakyReLU(0.2),

            nn.Linear(
                hidden_dim,
                latent_dim
            )
        )

    def forward(self, noise, family_id, variant_id):

        family_embedding = self.family_embedding(
            family_id
        )

        variant_embedding = self.variant_embedding(
            variant_id
        )

        x = torch.cat(
            [
                noise,
                family_embedding,
                variant_embedding
            ],
            dim=1
        )

        return self.network(x)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("GENERATING GAN LATENTS FOR ALL VARIANTS")
print("=" * 70)

print()
print("Device:", DEVICE)

# ============================================================
# CHECK FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING INPUT FILES")
print("=" * 70)

if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(
        f"\nGAN checkpoint not found:\n{CHECKPOINT}"
    )

if not os.path.exists(LATENT_METADATA):
    raise FileNotFoundError(
        f"\nLatent metadata not found:\n{LATENT_METADATA}"
    )

print("Found GAN checkpoint:")
print(CHECKPOINT)

print()
print("Found latent metadata:")
print(LATENT_METADATA)

# ============================================================
# LOAD CHECKPOINT
# ============================================================

print()
print("=" * 70)
print("LOADING GAN CHECKPOINT")
print("=" * 70)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

latent_dim = int(checkpoint["latent_dim"])
noise_dim = int(checkpoint["noise_dim"])
family_count = int(checkpoint["family_count"])
variant_count = int(checkpoint["variant_count"])
embed_dim = int(checkpoint["embed_dim"])
hidden_dim = int(checkpoint["hidden_dim"])

print()
print("Checkpoint information:")
print("Epoch          :", checkpoint.get("epoch"))
print("Family count   :", family_count)
print("Variant count  :", variant_count)
print("Latent dim     :", latent_dim)
print("Noise dim      :", noise_dim)
print("Embedding dim  :", embed_dim)
print("Hidden dim     :", hidden_dim)

# ============================================================
# CREATE GENERATOR
# ============================================================

print()
print("=" * 70)
print("CREATING GENERATOR")
print("=" * 70)

generator = Generator(
    noise_dim=noise_dim,
    family_count=family_count,
    variant_count=variant_count,
    embed_dim=embed_dim,
    hidden_dim=hidden_dim,
    latent_dim=latent_dim
).to(DEVICE)

generator.load_state_dict(
    checkpoint["generator_state_dict"]
)

generator.eval()

print("Generator loaded successfully.")

# ============================================================
# LOAD METADATA
# ============================================================

print()
print("=" * 70)
print("LOADING LATENT METADATA")
print("=" * 70)

metadata = pd.read_csv(LATENT_METADATA)

print("Metadata rows:", len(metadata))

required_columns = [
    "family_id",
    "variant_id"
]

for column in required_columns:

    if column not in metadata.columns:
        raise ValueError(
            f"Required column missing from metadata: {column}"
        )

# ============================================================
# VALIDATE METADATA
# ============================================================

print()
print("=" * 70)
print("VALIDATING METADATA")
print("=" * 70)

metadata["family_id"] = metadata["family_id"].astype(int)
metadata["variant_id"] = metadata["variant_id"].astype(int)

families_in_data = sorted(
    metadata["family_id"].unique()
)

variants_in_data = sorted(
    metadata["variant_id"].unique()
)

print("Families found :", len(families_in_data))
print("Variants found :", len(variants_in_data))

print()
print("Family IDs:", families_in_data)
print("Variant IDs:", variants_in_data)

if len(families_in_data) != family_count:
    print()
    print("WARNING:")
    print(
        "Number of families in metadata does not match "
        "checkpoint family count."
    )

if len(variants_in_data) != variant_count:
    print()
    print("WARNING:")
    print(
        "Number of variants in metadata does not match "
        "checkpoint variant count."
    )

# ============================================================
# VARIANT → FAMILY MAPPING
# ============================================================

print()
print("=" * 70)
print("CHECKING VARIANT / FAMILY MAPPING")
print("=" * 70)

variant_family = (
    metadata[
        ["variant_id", "family_id"]
    ]
    .drop_duplicates()
    .sort_values("variant_id")
)

duplicate_variant_family = (
    variant_family
    .groupby("variant_id")["family_id"]
    .nunique()
)

bad_variants = duplicate_variant_family[
    duplicate_variant_family > 1
]

if len(bad_variants) > 0:

    print()
    print("ERROR:")
    print("Some variants belong to multiple families:")

    print(bad_variants)

    raise ValueError(
        "Variant/family consistency check failed."
    )

print("Variant → family consistency: OK")

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print()
print("Output directory:")
print(OUTPUT_DIR)

# ============================================================
# GENERATE ALL VARIANTS
# ============================================================

print()
print("=" * 70)
print("GENERATING LATENT VECTORS")
print("=" * 70)

generation_summary = []

total_generated = 0

with torch.no_grad():

    for index, row in variant_family.iterrows():

        variant_id = int(row["variant_id"])
        family_id = int(row["family_id"])

        real_count = int(
            (
                metadata["variant_id"]
                == variant_id
            ).sum()
        )

        print()
        print(
            f"[{len(generation_summary) + 1:02d}/"
            f"{len(variant_family):02d}] "
            f"Family {family_id} | "
            f"Variant {variant_id} | "
            f"Real APKs: {real_count}"
        )

        # ----------------------------------------------------
        # RANDOM NOISE
        # ----------------------------------------------------

        noise = torch.randn(
            SAMPLES_PER_VARIANT,
            noise_dim,
            device=DEVICE
        )

        # ----------------------------------------------------
        # CONDITION IDS
        # ----------------------------------------------------

        family_tensor = torch.full(
            (
                SAMPLES_PER_VARIANT,
            ),
            family_id,
            dtype=torch.long,
            device=DEVICE
        )

        variant_tensor = torch.full(
            (
                SAMPLES_PER_VARIANT,
            ),
            variant_id,
            dtype=torch.long,
            device=DEVICE
        )

        # ----------------------------------------------------
        # GENERATE
        # ----------------------------------------------------

        generated = generator(
            noise,
            family_tensor,
            variant_tensor
        )

        generated = (
            generated
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if generated.shape != (
            SAMPLES_PER_VARIANT,
            latent_dim
        ):
            raise ValueError(
                f"Unexpected generated shape: "
                f"{generated.shape}"
            )

        if not np.isfinite(generated).all():

            raise ValueError(
                f"Non-finite values found "
                f"for variant {variant_id}"
            )

        # ----------------------------------------------------
        # SAVE NPY
        # ----------------------------------------------------

        npy_file = os.path.join(
            OUTPUT_DIR,
            f"family_{family_id}_"
            f"variant_{variant_id}_latent.npy"
        )

        np.save(
            npy_file,
            generated
        )

        # ----------------------------------------------------
        # SAVE CSV
        # ----------------------------------------------------

        latent_columns = [
            f"latent_{i}"
            for i in range(latent_dim)
        ]

        generated_df = pd.DataFrame(
            generated,
            columns=latent_columns
        )

        generated_df.insert(
            0,
            "sample_id",
            np.arange(SAMPLES_PER_VARIANT)
        )

        generated_df.insert(
            1,
            "family_id",
            family_id
        )

        generated_df.insert(
            2,
            "variant_id",
            variant_id
        )

        csv_file = os.path.join(
            OUTPUT_DIR,
            f"family_{family_id}_"
            f"variant_{variant_id}_latent.csv"
        )

        generated_df.to_csv(
            csv_file,
            index=False
        )

        # ----------------------------------------------------
        # STATISTICS
        # ----------------------------------------------------

        generation_summary.append(
            {
                "family_id": family_id,
                "variant_id": variant_id,
                "real_apks": real_count,
                "generated_samples": SAMPLES_PER_VARIANT,
                "mean": float(generated.mean()),
                "std": float(generated.std()),
                "min": float(generated.min()),
                "max": float(generated.max())
            }
        )

        total_generated += SAMPLES_PER_VARIANT

        print(
            f"  Generated: {SAMPLES_PER_VARIANT}"
        )

        print(
            f"  Mean: {generated.mean():.6f}"
        )

        print(
            f"  Std : {generated.std():.6f}"
        )

# ============================================================
# SAVE SUMMARY
# ============================================================

print()
print("=" * 70)
print("SAVING GENERATION SUMMARY")
print("=" * 70)

summary_df = pd.DataFrame(
    generation_summary
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "generation_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)

print("Saved:")
print(summary_file)

# ============================================================
# SAVE COMBINED DATASET
# ============================================================

print()
print("=" * 70)
print("CREATING COMBINED GENERATED DATASET")
print("=" * 70)

all_generated = []

for item in generation_summary:

    family_id = item["family_id"]
    variant_id = item["variant_id"]

    npy_file = os.path.join(
        OUTPUT_DIR,
        f"family_{family_id}_"
        f"variant_{variant_id}_latent.npy"
    )

    vectors = np.load(npy_file)

    all_generated.append(vectors)

combined = np.vstack(
    all_generated
)

combined_file = os.path.join(
    OUTPUT_DIR,
    "all_generated_latents.npy"
)

np.save(
    combined_file,
    combined
)

print("Combined shape:")
print(combined.shape)

print()
print("Saved:")
print(combined_file)

# ============================================================
# COMBINED METADATA
# ============================================================

combined_metadata = []

for item in generation_summary:

    family_id = item["family_id"]
    variant_id = item["variant_id"]

    for sample_id in range(
        SAMPLES_PER_VARIANT
    ):

        combined_metadata.append(
            {
                "sample_id": sample_id,
                "family_id": family_id,
                "variant_id": variant_id
            }
        )

combined_metadata_df = pd.DataFrame(
    combined_metadata
)

combined_metadata_file = os.path.join(
    OUTPUT_DIR,
    "all_generated_metadata.csv"
)

combined_metadata_df.to_csv(
    combined_metadata_file,
    index=False
)

print()
print("Saved:")
print(combined_metadata_file)

# ============================================================
# FINAL VALIDATION
# ============================================================

print()
print("=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

expected_samples = (
    len(variant_family)
    * SAMPLES_PER_VARIANT
)

print()
print("Variants generated :", len(variant_family))
print("Samples per variant:", SAMPLES_PER_VARIANT)
print("Expected samples    :", expected_samples)
print("Actual samples      :", len(combined))

print()

if len(combined) == expected_samples:
    print("Sample count: OK")
else:
    print("ERROR: sample count mismatch")

print(
    "Latent dimensions:",
    combined.shape[1]
)

print(
    "Finite values:",
    np.isfinite(combined).all()
)

print()
print("Overall generated latent statistics:")
print(
    "Min  :",
    float(combined.min())
)

print(
    "Max  :",
    float(combined.max())
)

print(
    "Mean :",
    float(combined.mean())
)

print(
    "Std  :",
    float(combined.std())
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("GENERATION COMPLETE")
print("=" * 70)

print()
print("Families          :", len(families_in_data))
print("Variants          :", len(variant_family))
print("Samples/variant   :", SAMPLES_PER_VARIANT)
print("Total generated   :", total_generated)
print("Latent dimensions :", latent_dim)

print()
print("Output directory:")
print(OUTPUT_DIR)

print()
print("Files created:")
print("  Individual variant .npy files")
print("  Individual variant .csv files")
print("  generation_summary.csv")
print("  all_generated_latents.npy")
print("  all_generated_metadata.csv")

print()
print("=" * 70)
print("DONE")
print("=" * 70)