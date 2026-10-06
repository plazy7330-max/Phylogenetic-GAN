import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

AE_CHECKPOINT = os.path.join(
    BASE_DIR,
    "autoencoder",
    "malware_autoencoder_best.pth"
)

GENERATED_LATENTS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "generated_latents.npy"
)

REAL_MATRIX = os.path.join(
    BASE_DIR,
    "drebin_matrix.npz"
)

REAL_FAMILY_IDS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "family_ids.npy"
)

REAL_VARIANT_IDS = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "variant_ids.npy"
)

LATENT_METADATA = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "latent_metadata.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "threshold_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PRINT HELPERS
# ============================================================

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# AUTOENCODER
# ============================================================

class Autoencoder(nn.Module):

    def __init__(self, input_dim, latent_dim):

        super().__init__()

        # IMPORTANT:
        # This architecture matches the checkpoint:
        #
        # 7942 -> 1024 -> 512 -> 256 -> 64
        # 64 -> 256 -> 512 -> 1024 -> 7942

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),

            nn.Linear(1024, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, latent_dim)
        )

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
        return self.decode(z)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("AUTOENCODER DECODER THRESHOLD ANALYSIS")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

section("CHECKING FILES")

required_files = {
    "Autoencoder checkpoint": AE_CHECKPOINT,
    "Generated latents": GENERATED_LATENTS,
    "Real matrix": REAL_MATRIX,
    "Real family IDs": REAL_FAMILY_IDS,
    "Real variant IDs": REAL_VARIANT_IDS,
    "GAN metadata": LATENT_METADATA,
}

for name, path in required_files.items():

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{name} not found:\n{path}"
        )

    print(f"Found: {path}")


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")

print()
print("Device:", device)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

section("LOADING AUTOENCODER CHECKPOINT")

checkpoint = torch.load(
    AE_CHECKPOINT,
    map_location=device,
    weights_only=False
)

print("Checkpoint loaded successfully.")

print()
print("Checkpoint information:")

for key in [
    "input_dim",
    "latent_dim",
    "epoch",
    "val_loss",
    "pos_weight"
]:

    if key in checkpoint:
        print(
            f"{key:<15}: {checkpoint[key]}"
        )


input_dim = int(
    checkpoint["input_dim"]
)

latent_dim = int(
    checkpoint["latent_dim"]
)


# ============================================================
# CREATE MODEL
# ============================================================

section("CREATING AUTOENCODER")

model = Autoencoder(
    input_dim=input_dim,
    latent_dim=latent_dim
)

state_dict = checkpoint[
    "model_state_dict"
]

model.load_state_dict(
    state_dict,
    strict=True
)

model.to(device)
model.eval()

print(
    f"Input dimension : {input_dim}"
)

print(
    f"Latent dimension: {latent_dim}"
)

print("Model loaded successfully.")


# ============================================================
# LOAD GENERATED LATENTS
# ============================================================

section("LOADING GENERATED LATENTS")

generated_latents = np.load(
    GENERATED_LATENTS
)

print(
    f"Generated latent shape : "
    f"{generated_latents.shape}"
)

if generated_latents.ndim != 2:
    raise RuntimeError(
        "Generated latent matrix must be 2-dimensional."
    )

if generated_latents.shape[1] != latent_dim:
    raise RuntimeError(
        f"Latent dimension mismatch.\n"
        f"Checkpoint: {latent_dim}\n"
        f"Generated : {generated_latents.shape[1]}"
    )

print("Latent dimension: OK")


# ============================================================
# LOAD REAL MATRIX
# ============================================================

section("LOADING REAL DATA")

real_matrix = sparse.load_npz(
    REAL_MATRIX
)

print(
    f"Full real matrix : "
    f"{real_matrix.shape}"
)

print(
    f"Full real NNZ    : "
    f"{real_matrix.nnz}"
)


# ============================================================
# MAP 1839 GAN SAMPLES
# ============================================================

section("LOADING GAN METADATA")

metadata = pd.read_csv(
    LATENT_METADATA
)

print(
    f"GAN metadata rows : "
    f"{len(metadata)}"
)

if "filename" not in metadata.columns:
    raise RuntimeError(
        "latent_metadata.csv does not contain filename."
    )

full_metadata_path = os.path.join(
    BASE_DIR,
    "metadata.csv"
)

if not os.path.exists(full_metadata_path):
    raise FileNotFoundError(
        f"Missing:\n{full_metadata_path}"
    )

full_metadata = pd.read_csv(
    full_metadata_path
)

print(
    f"Full metadata rows : "
    f"{len(full_metadata)}"
)


# ============================================================
# BUILD ROW LOOKUP
# ============================================================

filename_to_row = {
    str(filename): idx
    for idx, filename
    in enumerate(
        full_metadata["filename"]
    )
}

selected_rows = []

missing = []

for filename in metadata["filename"].astype(str):

    if filename not in filename_to_row:

        missing.append(filename)

    else:

        selected_rows.append(
            filename_to_row[filename]
        )


if missing:

    raise RuntimeError(
        f"{len(missing)} GAN files could not "
        f"be mapped to metadata.csv."
    )

selected_rows = np.asarray(
    selected_rows,
    dtype=np.int64
)

real_gan_matrix = real_matrix[
    selected_rows
]

print(
    f"Real GAN subset : "
    f"{real_gan_matrix.shape}"
)


# ============================================================
# REAL FEATURE COUNTS
# ============================================================

section("REAL FEATURE COUNT BASELINE")

real_feature_counts = np.asarray(
    real_gan_matrix.sum(axis=1)
).flatten()

print(
    f"Real samples       : "
    f"{len(real_feature_counts)}"
)

print(
    f"Real min           : "
    f"{real_feature_counts.min():.2f}"
)

print(
    f"Real max           : "
    f"{real_feature_counts.max():.2f}"
)

print(
    f"Real mean          : "
    f"{real_feature_counts.mean():.2f}"
)

print(
    f"Real median        : "
    f"{np.median(real_feature_counts):.2f}"
)

print(
    f"Real std           : "
    f"{real_feature_counts.std():.2f}"
)


# ============================================================
# DECODE GENERATED LATENTS
# ============================================================

section("DECODING GENERATED LATENTS")

batch_size = 128

decoded_batches = []

with torch.no_grad():

    total = len(generated_latents)

    for start in range(
        0,
        total,
        batch_size
    ):

        end = min(
            start + batch_size,
            total
        )

        batch = torch.tensor(
            generated_latents[start:end],
            dtype=torch.float32,
            device=device
        )

        decoded = model.decode(
            batch
        )

        decoded_batches.append(
            decoded.cpu().numpy()
        )

        if (
            end % 1000 == 0
            or end == total
        ):

            print(
                f"Decoded "
                f"{end:5d} / {total}"
            )


decoded = np.vstack(
    decoded_batches
)

print()
print(
    f"Decoded shape : "
    f"{decoded.shape}"
)

print(
    f"Decoded min   : "
    f"{decoded.min():.6f}"
)

print(
    f"Decoded max   : "
    f"{decoded.max():.6f}"
)

print(
    f"Decoded mean  : "
    f"{decoded.mean():.6f}"
)

print(
    f"Decoded std   : "
    f"{decoded.std():.6f}"
)


# ============================================================
# CHECK DECODER OUTPUT
# ============================================================

section("DECODER OUTPUT ANALYSIS")

print(
    "Percentage of outputs below 0:"
)

print(
    f"{(decoded < 0).mean() * 100:.2f}%"
)

print(
    "Percentage of outputs between 0 and 1:"
)

print(
    f"{((decoded >= 0) & (decoded <= 1)).mean() * 100:.2f}%"
)

print(
    "Percentage of outputs above 1:"
)

print(
    f"{(decoded > 1).mean() * 100:.2f}%"
)


# ============================================================
# IMPORTANT:
# THE AUTOENCODER CHECKPOINT WAS TRAINED USING BCE-STYLE
# RECONSTRUCTION. IF THE DECODER DOES NOT HAVE SIGMOID,
# WE SHOULD CONVERT ITS RAW OUTPUTS TO PROBABILITIES.
# ============================================================

probabilities = 1.0 / (
    1.0 + np.exp(
        -np.clip(decoded, -50, 50)
    )
)

print()
print(
    "After sigmoid:"
)

print(
    f"Probability min  : "
    f"{probabilities.min():.6f}"
)

print(
    f"Probability max  : "
    f"{probabilities.max():.6f}"
)

print(
    f"Probability mean : "
    f"{probabilities.mean():.6f}"
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

section("THRESHOLD ANALYSIS")

thresholds = [
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.175,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90
]

results = []

real_mean = float(
    real_feature_counts.mean()
)

real_median = float(
    np.median(real_feature_counts)
)

real_std = float(
    real_feature_counts.std()
)

print(
    f"{'Threshold':>10} "
    f"{'Mean':>10} "
    f"{'Median':>10} "
    f"{'Std':>10} "
    f"{'Min':>8} "
    f"{'Max':>8} "
    f"{'Diff':>10}"
)

print("-" * 75)

for threshold in thresholds:

    binary = (
        probabilities >= threshold
    )

    counts = binary.sum(
        axis=1
    )

    mean_count = float(
        counts.mean()
    )

    median_count = float(
        np.median(counts)
    )

    std_count = float(
        counts.std()
    )

    min_count = int(
        counts.min()
    )

    max_count = int(
        counts.max()
    )

    mean_difference = (
        mean_count -
        real_mean
    )

    print(
        f"{threshold:10.3f} "
        f"{mean_count:10.2f} "
        f"{median_count:10.2f} "
        f"{std_count:10.2f} "
        f"{min_count:8d} "
        f"{max_count:8d} "
        f"{mean_difference:10.2f}"
    )

    results.append({
        "threshold": threshold,
        "generated_mean": mean_count,
        "generated_median": median_count,
        "generated_std": std_count,
        "generated_min": min_count,
        "generated_max": max_count,
        "real_mean": real_mean,
        "real_median": real_median,
        "real_std": real_std,
        "mean_difference": mean_difference,
        "absolute_mean_difference":
            abs(mean_difference)
    })


results_df = pd.DataFrame(
    results
)


# ============================================================
# BEST THRESHOLDS
# ============================================================

section("BEST THRESHOLDS")

best = results_df.sort_values(
    "absolute_mean_difference"
).head(5)

print(
    best[
        [
            "threshold",
            "generated_mean",
            "generated_median",
            "generated_std",
            "absolute_mean_difference"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

section("SAVING RESULTS")

results_path = os.path.join(
    OUTPUT_DIR,
    "decoder_threshold_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print(
    f"Saved:\n{results_path}"
)


# ============================================================
# SAVE DECODER OUTPUT
# ============================================================

decoded_path = os.path.join(
    OUTPUT_DIR,
    "decoded_raw_output.npy"
)

np.save(
    decoded_path,
    decoded.astype(
        np.float32
    )
)

print(
    f"Saved:\n{decoded_path}"
)


probability_path = os.path.join(
    OUTPUT_DIR,
    "decoded_probabilities.npy"
)

np.save(
    probability_path,
    probabilities.astype(
        np.float32
    )
)

print(
    f"Saved:\n{probability_path}"
)


# ============================================================
# SAVE BINARY FEATURES FOR BEST THRESHOLD
# ============================================================

best_threshold = float(
    best.iloc[0]["threshold"]
)

best_binary = (
    probabilities >= best_threshold
).astype(
    np.uint8
)

best_binary_path = os.path.join(
    OUTPUT_DIR,
    "generated_features_best_threshold.npy"
)

np.save(
    best_binary_path,
    best_binary
)

print(
    f"Best threshold: "
    f"{best_threshold}"
)

print(
    f"Saved:\n{best_binary_path}"
)


# ============================================================
# FINAL
# ============================================================

section("FINAL SUMMARY")

print(
    f"Real mean features/sample      : "
    f"{real_mean:.2f}"
)

print(
    f"Real median features/sample    : "
    f"{real_median:.2f}"
)

print(
    f"Generated samples              : "
    f"{len(generated_latents)}"
)

print(
    f"Best threshold                 : "
    f"{best_threshold:.3f}"
)

print(
    f"Generated mean at best threshold: "
    f"{best.iloc[0]['generated_mean']:.2f}"
)

print(
    f"Generated median at best threshold: "
    f"{best.iloc[0]['generated_median']:.2f}"
)

print()
print(
    "Results directory:"
)

print(
    OUTPUT_DIR
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)