import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

AUTOENCODER_PATH = os.path.join(
    BASE_DIR,
    "autoencoder",
    "malware_autoencoder_best.pth"
)

GENERATED_LATENTS_PATH = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "generated_latents.npy"
)

GENERATED_FAMILY_PATH = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "generated_family_ids.npy"
)

GENERATED_VARIANT_PATH = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "generated_variant_ids.npy"
)

VOCABULARY_PATH = os.path.join(
    BASE_DIR,
    "drebin_vocabulary.txt"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset",
    "cgan",
    "evaluation",
    "decoded"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DECODING GENERATED GAN LATENT VECTORS")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING FILES")
print("=" * 70)

required_files = [
    AUTOENCODER_PATH,
    GENERATED_LATENTS_PATH,
    GENERATED_FAMILY_PATH,
    GENERATED_VARIANT_PATH,
    VOCABULARY_PATH
]

for file in required_files:
    if not os.path.exists(file):
        print(f"\nERROR: Required file not found:")
        print(file)
        sys.exit(1)

    print(f"Found: {file}")


# ============================================================
# LOAD GENERATED LATENTS
# ============================================================

print("\n" + "=" * 70)
print("LOADING GENERATED LATENTS")
print("=" * 70)

generated_latents = np.load(GENERATED_LATENTS_PATH)
family_ids = np.load(GENERATED_FAMILY_PATH)
variant_ids = np.load(GENERATED_VARIANT_PATH)

print(f"Latent shape : {generated_latents.shape}")
print(f"Family shape : {family_ids.shape}")
print(f"Variant shape: {variant_ids.shape}")


# ============================================================
# VALIDATE INPUT
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING INPUT")
print("=" * 70)

if generated_latents.ndim != 2:
    raise ValueError(
        f"Generated latent array must be 2-D, got {generated_latents.ndim}-D"
    )

if len(generated_latents) != len(family_ids):
    raise ValueError("Latent/family count mismatch")

if len(generated_latents) != len(variant_ids):
    raise ValueError("Latent/variant count mismatch")

if not np.isfinite(generated_latents).all():
    raise ValueError("Generated latent vectors contain NaN or Inf")

print(f"Number of samples: {len(generated_latents)}")
print(f"Latent dimension : {generated_latents.shape[1]}")
print("Latent/family alignment : OK")
print("Latent/variant alignment: OK")
print("Finite-value check       : OK")


# ============================================================
# LOAD AUTOENCODER CHECKPOINT
# ============================================================

print("\n" + "=" * 70)
print("LOADING AUTOENCODER CHECKPOINT")
print("=" * 70)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    AUTOENCODER_PATH,
    map_location=device,
    weights_only=False
)

print(f"Checkpoint loaded: {AUTOENCODER_PATH}")

print("\nCheckpoint keys:")
for key in checkpoint.keys():
    print(f"  {key}")

state_dict = checkpoint["model_state_dict"]

checkpoint_input_dim = int(checkpoint["input_dim"])
checkpoint_latent_dim = int(checkpoint["latent_dim"])

print(f"\nCheckpoint input dimension : {checkpoint_input_dim}")
print(f"Checkpoint latent dimension: {checkpoint_latent_dim}")
print(f"Device                     : {device}")


# ============================================================
# INSPECT CHECKPOINT ARCHITECTURE
# ============================================================

print("\n" + "=" * 70)
print("INSPECTING CHECKPOINT ARCHITECTURE")
print("=" * 70)

print("\nEncoder layers found:")

encoder_weights = []

for key, value in state_dict.items():

    if key.startswith("encoder.") and key.endswith(".weight"):

        if value.ndim == 2:
            layer_index = int(key.split(".")[1])

            in_features = value.shape[1]
            out_features = value.shape[0]

            encoder_weights.append(
                (layer_index, in_features, out_features)
            )

            print(
                f"  encoder.{layer_index}: "
                f"{in_features} -> {out_features}"
            )


print("\nDecoder layers found:")

decoder_weights = []

for key, value in state_dict.items():

    if key.startswith("decoder.") and key.endswith(".weight"):

        if value.ndim == 2:
            layer_index = int(key.split(".")[1])

            in_features = value.shape[1]
            out_features = value.shape[0]

            decoder_weights.append(
                (layer_index, in_features, out_features)
            )

            print(
                f"  decoder.{layer_index}: "
                f"{in_features} -> {out_features}"
            )


encoder_weights.sort()
decoder_weights.sort()


if not encoder_weights:
    raise RuntimeError("Could not determine encoder architecture")

if not decoder_weights:
    raise RuntimeError("Could not determine decoder architecture")


# ============================================================
# BUILD EXACT ARCHITECTURE
# ============================================================

print("\n" + "=" * 70)
print("RECONSTRUCTING AUTOENCODER ARCHITECTURE")
print("=" * 70)


class Autoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        encoder_layers,
        decoder_layers,
        state_dict
    ):

        super().__init__()

        self.input_dim = input_dim

        # ----------------------------------------------------
        # ENCODER
        # ----------------------------------------------------

        encoder_modules = []

        encoder_layer_indices = {
            x[0] for x in encoder_layers
        }

        for index, in_dim, out_dim in encoder_layers:

            encoder_modules.append(
                nn.Linear(in_dim, out_dim)
            )

            # Check what follows this Linear layer
            next_index = index + 1

            # BatchNorm parameters are stored at this index
            bn_weight_key = (
                f"encoder.{next_index}.weight"
            )

            if bn_weight_key in state_dict:

                bn_weight = state_dict[bn_weight_key]

                if bn_weight.ndim == 1:

                    encoder_modules.append(
                        nn.BatchNorm1d(out_dim)
                    )

                    next_index += 1

            # Determine whether this is the latent layer
            if out_dim != checkpoint_latent_dim:

                encoder_modules.append(
                    nn.ReLU()
                )

        self.encoder = nn.Sequential(
            *encoder_modules
        )

        # ----------------------------------------------------
        # DECODER
        # ----------------------------------------------------

        decoder_modules = []

        for index, in_dim, out_dim in decoder_layers:

            decoder_modules.append(
                nn.Linear(in_dim, out_dim)
            )

            next_index = index + 1

            bn_weight_key = (
                f"decoder.{next_index}.weight"
            )

            if bn_weight_key in state_dict:

                bn_weight = state_dict[bn_weight_key]

                if bn_weight.ndim == 1:

                    decoder_modules.append(
                        nn.BatchNorm1d(out_dim)
                    )

                    next_index += 1

            # Final decoder layer uses sigmoid
            if out_dim != input_dim:

                decoder_modules.append(
                    nn.ReLU()
                )
            else:

                decoder_modules.append(
                    nn.Sigmoid()
                )

        self.decoder = nn.Sequential(
            *decoder_modules
        )

    def forward(self, x):

        z = self.encoder(x)

        reconstructed = self.decoder(z)

        return reconstructed

    def decode(self, z):

        return self.decoder(z)


# ============================================================
# CREATE MODEL
# ============================================================

print("\nCreating model from checkpoint structure...")

model = Autoencoder(
    input_dim=checkpoint_input_dim,
    encoder_layers=encoder_weights,
    decoder_layers=decoder_weights,
    state_dict=state_dict
)

model = model.to(device)

print("\nModel created.")

print(
    f"Encoder modules: {len(model.encoder)}"
)

print(
    f"Decoder modules: {len(model.decoder)}"
)


# ============================================================
# SHOW MODEL
# ============================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

print(model)


# ============================================================
# LOAD WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("LOADING CHECKPOINT WEIGHTS")
print("=" * 70)

try:

    model.load_state_dict(
        state_dict,
        strict=True
    )

    print("Checkpoint loaded successfully.")

except RuntimeError as e:

    print("\nCHECKPOINT LOADING FAILED")
    print("--------------------------------")

    print(e)

    print(
        "\nThe checkpoint structure could not be reproduced "
        "automatically."
    )

    sys.exit(1)


model.eval()


# ============================================================
# LOAD VOCABULARY
# ============================================================

print("\n" + "=" * 70)
print("LOADING DREBIN VOCABULARY")
print("=" * 70)

with open(
    VOCABULARY_PATH,
    "r",
    encoding="utf-8"
) as f:

    vocabulary = [
        line.strip()
        for line in f
        if line.strip()
    ]

print(
    f"Vocabulary size: {len(vocabulary)}"
)

if len(vocabulary) != checkpoint_input_dim:

    print(
        "\nWARNING:"
    )

    print(
        f"Vocabulary size = {len(vocabulary)}"
    )

    print(
        f"Model input dim = {checkpoint_input_dim}"
    )

    print(
        "They do not match."
    )

    sys.exit(1)

print("Vocabulary/model alignment: OK")


# ============================================================
# DECODE
# ============================================================

print("\n" + "=" * 70)
print("DECODING LATENT VECTORS")
print("=" * 70)

latent_tensor = torch.tensor(
    generated_latents,
    dtype=torch.float32,
    device=device
)

decoded_chunks = []

batch_size = 64

with torch.no_grad():

    total = len(latent_tensor)

    for start in range(
        0,
        total,
        batch_size
    ):

        end = min(
            start + batch_size,
            total
        )

        batch = latent_tensor[start:end]

        decoded = model.decode(batch)

        decoded_chunks.append(
            decoded.cpu().numpy()
        )

        if end % 640 == 0 or end == total:

            print(
                f"Processed {end:5d} / {total}"
            )


decoded = np.concatenate(
    decoded_chunks,
    axis=0
)


# ============================================================
# VALIDATE DECODED DATA
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING DECODED DATA")
print("=" * 70)

print(
    f"Decoded shape : {decoded.shape}"
)

print(
    f"Min           : {decoded.min():.6f}"
)

print(
    f"Max           : {decoded.max():.6f}"
)

print(
    f"Mean          : {decoded.mean():.6f}"
)

print(
    f"Std           : {decoded.std():.6f}"
)

if not np.isfinite(decoded).all():

    raise ValueError(
        "Decoded matrix contains NaN or Inf"
    )

print("Finite-value check: OK")


# ============================================================
# CONVERT TO BINARY MULTI-HOT
# ============================================================

print("\n" + "=" * 70)
print("CONVERTING TO MULTI-HOT FEATURES")
print("=" * 70)

# Standard threshold for sigmoid decoder
threshold = 0.5

binary_features = (
    decoded >= threshold
).astype(np.uint8)

print(
    f"Threshold: {threshold}"
)

print(
    f"Binary matrix shape: {binary_features.shape}"
)

feature_counts = binary_features.sum(
    axis=1
)

print(
    f"Minimum features/sample: "
    f"{feature_counts.min()}"
)

print(
    f"Maximum features/sample: "
    f"{feature_counts.max()}"
)

print(
    f"Mean features/sample: "
    f"{feature_counts.mean():.2f}"
)

print(
    f"Median features/sample: "
    f"{np.median(feature_counts):.2f}"
)


# ============================================================
# REMOVE EMPTY SAMPLES
# ============================================================

empty_mask = feature_counts == 0

empty_count = int(
    empty_mask.sum()
)

print(
    f"\nEmpty generated samples: {empty_count}"
)

if empty_count > 0:

    print(
        "WARNING: Some generated samples contain "
        "no features at threshold 0.5."
    )


# ============================================================
# SAVE DECODED NUMPY ARRAYS
# ============================================================

print("\n" + "=" * 70)
print("SAVING DECODED DATA")
print("=" * 70)

decoded_path = os.path.join(
    OUTPUT_DIR,
    "decoded_feature_probabilities.npy"
)

binary_path = os.path.join(
    OUTPUT_DIR,
    "decoded_feature_matrix.npy"
)

np.save(
    decoded_path,
    decoded.astype(np.float32)
)

np.save(
    binary_path,
    binary_features
)

print(
    f"Saved:\n{decoded_path}"
)

print(
    f"Saved:\n{binary_path}"
)


# ============================================================
# CREATE FEATURE CSV
# ============================================================

print("\nCreating feature CSV...")

rows = []

for i in range(
    len(binary_features)
):

    active_indices = np.where(
        binary_features[i] == 1
    )[0]

    features = [
        vocabulary[j]
        for j in active_indices
    ]

    rows.append({

        "sample_id":
            i,

        "family_id":
            int(family_ids[i]),

        "variant_id":
            int(variant_ids[i]),

        "feature_count":
            len(features),

        "features":
            "|".join(features)
    })


feature_csv = os.path.join(
    OUTPUT_DIR,
    "generated_features.csv"
)

feature_df = pd.DataFrame(rows)

feature_df.to_csv(
    feature_csv,
    index=False
)

print(
    f"Saved:\n{feature_csv}"
)


# ============================================================
# CREATE METADATA
# ============================================================

metadata = pd.DataFrame({

    "sample_id":
        np.arange(
            len(binary_features)
        ),

    "family_id":
        family_ids.astype(int),

    "variant_id":
        variant_ids.astype(int),

    "feature_count":
        feature_counts.astype(int)

})

metadata_path = os.path.join(
    OUTPUT_DIR,
    "decoded_metadata.csv"
)

metadata.to_csv(
    metadata_path,
    index=False
)

print(
    f"Saved:\n{metadata_path}"
)


# ============================================================
# FAMILY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("GENERATED FEATURE SUMMARY BY FAMILY")
print("=" * 70)

for family in sorted(
    np.unique(family_ids)
):

    mask = family_ids == family

    counts = feature_counts[mask]

    print(
        f"Family {family:2d}: "
        f"samples={mask.sum():4d} "
        f"mean_features={counts.mean():7.2f} "
        f"min={counts.min():3d} "
        f"max={counts.max():3d}"
    )


# ============================================================
# VARIANT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("GENERATED FEATURE SUMMARY BY VARIANT")
print("=" * 70)

unique_conditions = sorted(
    set(
        zip(
            family_ids.tolist(),
            variant_ids.tolist()
        )
    )
)

variant_rows = []

for family, variant in unique_conditions:

    mask = (
        (family_ids == family) &
        (variant_ids == variant)
    )

    counts = feature_counts[mask]

    variant_rows.append({

        "family_id":
            int(family),

        "variant_id":
            int(variant),

        "samples":
            int(mask.sum()),

        "mean_features":
            float(counts.mean()),

        "min_features":
            int(counts.min()),

        "max_features":
            int(counts.max()),

        "median_features":
            float(np.median(counts))

    })

variant_df = pd.DataFrame(
    variant_rows
)

variant_summary_path = os.path.join(
    OUTPUT_DIR,
    "variant_feature_summary.csv"
)

variant_df.to_csv(
    variant_summary_path,
    index=False
)

print(
    f"Saved:\n{variant_summary_path}"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DECODING COMPLETE")
print("=" * 70)

print(
    f"Generated samples : {len(generated_latents)}"
)

print(
    f"Latent dimensions : {generated_latents.shape[1]}"
)

print(
    f"Drebin dimensions : {decoded.shape[1]}"
)

print(
    f"Families          : "
    f"{len(np.unique(family_ids))}"
)

print(
    f"Variants          : "
    f"{len(unique_conditions)}"
)

print(
    f"Mean features/sample: "
    f"{feature_counts.mean():.2f}"
)

print("\nFiles created:")

print(
    f"  {decoded_path}"
)

print(
    f"  {binary_path}"
)

print(
    f"  {feature_csv}"
)

print(
    f"  {metadata_path}"
)

print(
    f"  {variant_summary_path}"
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)