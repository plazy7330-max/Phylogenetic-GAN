import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from collections import Counter

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

GAN_DIR = os.path.join(BASE_DIR, "gan_dataset")
CGAN_DIR = os.path.join(GAN_DIR, "cgan")

CHECKPOINT_FILE = os.path.join(
    CGAN_DIR,
    "conditional_gan_best.pth"
)

LATENT_FILE = os.path.join(
    GAN_DIR,
    "latent_vectors.npy"
)

FAMILY_FILE = os.path.join(
    GAN_DIR,
    "family_ids.npy"
)

VARIANT_FILE = os.path.join(
    GAN_DIR,
    "variant_ids.npy"
)

OUTPUT_DIR = os.path.join(
    CGAN_DIR,
    "evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CONDITIONAL GAN EVALUATION")
print("=" * 70)

# ============================================================
# CHECK FILES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING FILES")
print("=" * 70)

required_files = [
    CHECKPOINT_FILE,
    LATENT_FILE,
    FAMILY_FILE,
    VARIANT_FILE
]

for file in required_files:

    if not os.path.exists(file):
        raise FileNotFoundError(
            f"\nRequired file not found:\n{file}"
        )

    print("Found:", file)

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", device)

# ============================================================
# LOAD REAL LATENTS
# ============================================================

print("\n" + "=" * 70)
print("LOADING REAL LATENT DATA")
print("=" * 70)

real_latents = np.load(LATENT_FILE)
family_ids = np.load(FAMILY_FILE)
variant_ids = np.load(VARIANT_FILE)

print("Latent shape :", real_latents.shape)
print("Family shape :", family_ids.shape)
print("Variant shape:", variant_ids.shape)

if not (
    len(real_latents)
    == len(family_ids)
    == len(variant_ids)
):
    raise ValueError(
        "Latent vectors, family IDs and variant IDs are not aligned."
    )

print("Dataset alignment: OK")

# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\n" + "=" * 70)
print("LOADING GAN CHECKPOINT")
print("=" * 70)

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=device,
    weights_only=False
)

print("Checkpoint epoch :", checkpoint["epoch"])
print("Latent dimension :", checkpoint["latent_dim"])
print("Noise dimension  :", checkpoint["noise_dim"])
print("Families         :", checkpoint["family_count"])
print("Variants         :", checkpoint["variant_count"])
print("Embedding dim    :", checkpoint["embed_dim"])
print("Hidden dimension :", checkpoint["hidden_dim"])

latent_dim = int(checkpoint["latent_dim"])
noise_dim = int(checkpoint["noise_dim"])
family_count = int(checkpoint["family_count"])
variant_count = int(checkpoint["variant_count"])
embed_dim = int(checkpoint["embed_dim"])
hidden_dim = int(checkpoint["hidden_dim"])

# ============================================================
# GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(
        self,
        latent_dim,
        noise_dim,
        family_count,
        variant_count,
        embed_dim,
        hidden_dim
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

        # EXACT CHECKPOINT ARCHITECTURE
        #
        # network.0 = Linear(96, 128)
        # network.1 = BatchNorm(128)
        # network.2 = ReLU
        # network.3 = Linear(128, 128)
        # network.4 = BatchNorm(128)
        # network.5 = ReLU
        # network.6 = Linear(128, 128)
        # network.7 = ReLU
        # network.8 = Linear(128, 64)

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.BatchNorm1d(
                hidden_dim
            ),

            nn.ReLU(),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.BatchNorm1d(
                hidden_dim
            ),

            nn.ReLU(),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.ReLU(),

            nn.Linear(
                hidden_dim,
                latent_dim
            )
        )

    def forward(
        self,
        noise,
        family,
        variant
    ):

        family_emb = self.family_embedding(
            family
        )

        variant_emb = self.variant_embedding(
            variant
        )

        x = torch.cat(
            [
                noise,
                family_emb,
                variant_emb
            ],
            dim=1
        )

        return self.network(x)


# ============================================================
# CREATE GENERATOR
# ============================================================

print("\n" + "=" * 70)
print("CREATING GENERATOR")
print("=" * 70)

generator = Generator(
    latent_dim=latent_dim,
    noise_dim=noise_dim,
    family_count=family_count,
    variant_count=variant_count,
    embed_dim=embed_dim,
    hidden_dim=hidden_dim
).to(device)

# ============================================================
# LOAD WEIGHTS
# ============================================================

generator.load_state_dict(
    checkpoint["generator_state_dict"]
)

generator.eval()

print("Generator loaded successfully.")

# ============================================================
# PARAMETER CHECK
# ============================================================

generator_parameters = sum(
    p.numel()
    for p in generator.parameters()
)

print(
    "Generator parameters:",
    generator_parameters
)

# Expected:
# 56018

# ============================================================
# REAL DATA STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("REAL LATENT STATISTICS")
print("=" * 70)

print(
    "Min  :",
    float(real_latents.min())
)

print(
    "Max  :",
    float(real_latents.max())
)

print(
    "Mean :",
    float(real_latents.mean())
)

print(
    "Std  :",
    float(real_latents.std())
)

# ============================================================
# GENERATION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING SAMPLES")
print("=" * 70)

SAMPLES_PER_VARIANT = 100

generated_latents = []
generated_families = []
generated_variants = []

unique_conditions = sorted(
    set(
        zip(
            family_ids.tolist(),
            variant_ids.tolist()
        )
    )
)

print(
    "Unique family/variant conditions:",
    len(unique_conditions)
)

with torch.no_grad():

    for condition_index, (
        family_id,
        variant_id
    ) in enumerate(
        unique_conditions,
        start=1
    ):

        noise = torch.randn(
            SAMPLES_PER_VARIANT,
            noise_dim,
            device=device
        )

        family_tensor = torch.full(
            (SAMPLES_PER_VARIANT,),
            int(family_id),
            dtype=torch.long,
            device=device
        )

        variant_tensor = torch.full(
            (SAMPLES_PER_VARIANT,),
            int(variant_id),
            dtype=torch.long,
            device=device
        )

        output = generator(
            noise,
            family_tensor,
            variant_tensor
        )

        output = output.cpu().numpy()

        generated_latents.append(
            output
        )

        generated_families.extend(
            [family_id] * SAMPLES_PER_VARIANT
        )

        generated_variants.extend(
            [variant_id] * SAMPLES_PER_VARIANT
        )

        if (
            condition_index % 10 == 0
            or condition_index == len(unique_conditions)
        ):

            print(
                f"Processed {condition_index:3d} / "
                f"{len(unique_conditions)}"
            )

generated_latents = np.vstack(
    generated_latents
)

generated_families = np.array(
    generated_families
)

generated_variants = np.array(
    generated_variants
)

# ============================================================
# VALIDATE GENERATED DATA
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING GENERATED DATA")
print("=" * 70)

print(
    "Generated shape:",
    generated_latents.shape
)

print(
    "Min  :",
    float(generated_latents.min())
)

print(
    "Max  :",
    float(generated_latents.max())
)

print(
    "Mean :",
    float(generated_latents.mean())
)

print(
    "Std  :",
    float(generated_latents.std())
)

if not np.isfinite(
    generated_latents
).all():

    raise ValueError(
        "Generated latent vectors contain NaN or Inf."
    )

print("Finite-value check: OK")

# ============================================================
# GLOBAL STATISTICS COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("REAL vs GENERATED")
print("=" * 70)

real_mean = real_latents.mean()
real_std = real_latents.std()

gen_mean = generated_latents.mean()
gen_std = generated_latents.std()

print(
    f"Real mean       : {real_mean:.6f}"
)

print(
    f"Generated mean  : {gen_mean:.6f}"
)

print(
    f"Real std        : {real_std:.6f}"
)

print(
    f"Generated std   : {gen_std:.6f}"
)

mean_difference = abs(
    real_mean - gen_mean
)

std_difference = abs(
    real_std - gen_std
)

print(
    f"Mean difference : {mean_difference:.6f}"
)

print(
    f"Std difference  : {std_difference:.6f}"
)

# ============================================================
# SAVE GENERATED DATA
# ============================================================

print("\n" + "=" * 70)
print("SAVING GENERATED DATA")
print("=" * 70)

generated_npy = os.path.join(
    OUTPUT_DIR,
    "generated_latents.npy"
)

generated_family_npy = os.path.join(
    OUTPUT_DIR,
    "generated_family_ids.npy"
)

generated_variant_npy = os.path.join(
    OUTPUT_DIR,
    "generated_variant_ids.npy"
)

np.save(
    generated_npy,
    generated_latents
)

np.save(
    generated_family_npy,
    generated_families
)

np.save(
    generated_variant_npy,
    generated_variants
)

print("Saved:")
print(generated_npy)
print(generated_family_npy)
print(generated_variant_npy)

# ============================================================
# CSV
# ============================================================

latent_columns = [
    f"z_{i}"
    for i in range(latent_dim)
]

generated_df = pd.DataFrame(
    generated_latents,
    columns=latent_columns
)

generated_df.insert(
    0,
    "variant_id",
    generated_variants
)

generated_df.insert(
    0,
    "family_id",
    generated_families
)

generated_csv = os.path.join(
    OUTPUT_DIR,
    "generated_latents.csv"
)

generated_df.to_csv(
    generated_csv,
    index=False
)

print(
    "Saved:",
    generated_csv
)

# ============================================================
# FAMILY DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATED FAMILY DISTRIBUTION")
print("=" * 70)

family_counts = Counter(
    generated_families.tolist()
)

for family_id in sorted(
    family_counts
):

    print(
        f"Family {family_id:2d}: "
        f"{family_counts[family_id]:5d} samples"
    )

# ============================================================
# CONDITIONING CHECK
# ============================================================

print("\n" + "=" * 70)
print("CONDITIONING CHECK")
print("=" * 70)

real_conditions = set(
    zip(
        family_ids.tolist(),
        variant_ids.tolist()
    )
)

generated_conditions = set(
    zip(
        generated_families.tolist(),
        generated_variants.tolist()
    )
)

missing_conditions = (
    real_conditions -
    generated_conditions
)

unexpected_conditions = (
    generated_conditions -
    real_conditions
)

print(
    "Real conditions       :",
    len(real_conditions)
)

print(
    "Generated conditions  :",
    len(generated_conditions)
)

print(
    "Missing conditions    :",
    len(missing_conditions)
)

print(
    "Unexpected conditions :",
    len(unexpected_conditions)
)

if len(missing_conditions) == 0:

    print(
        "All real conditions generated: OK"
    )

else:

    print(
        "WARNING: Missing conditions detected."
    )

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(
    "Checkpoint epoch       :",
    checkpoint["epoch"]
)

print(
    "Real samples           :",
    len(real_latents)
)

print(
    "Generated samples      :",
    len(generated_latents)
)

print(
    "Latent dimensions      :",
    latent_dim
)

print(
    "Families               :",
    family_count
)

print(
    "Variants               :",
    variant_count
)

print(
    "Generated conditions   :",
    len(generated_conditions)
)

print(
    "Generator parameters   :",
    generator_parameters
)

print("\nFiles created:")

print(
    " ",
    generated_npy
)

print(
    " ",
    generated_family_npy
)

print(
    " ",
    generated_variant_npy
)

print(
    " ",
    generated_csv
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)