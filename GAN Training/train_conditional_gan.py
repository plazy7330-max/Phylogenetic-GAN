import os
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

GAN_DIR = os.path.join(
    BASE_DIR,
    "gan_dataset"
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
    GAN_DIR,
    "cgan"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# TRAINING PARAMETERS
# ============================================================

LATENT_DIM = 64

NOISE_DIM = 64

EMBED_DIM = 16

HIDDEN_DIM = 128

BATCH_SIZE = 64

LEARNING_RATE = 0.0002

EPOCHS = 300

# Save checkpoint every epoch if its generator loss
# improves over the previous best.
#
# We also save the FINAL checkpoint separately.

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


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
print("CONDITIONAL GAN - LATENT SPACE TRAINING")
print("=" * 70)

print()
print("Device :", DEVICE)


# ============================================================
# CHECK INPUT FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING INPUT FILES")
print("=" * 70)


required_files = [
    LATENT_FILE,
    FAMILY_FILE,
    VARIANT_FILE
]


for file in required_files:

    if not os.path.isfile(file):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{file}"
        )

    print("Found:", file)


# ============================================================
# LOAD DATA
# ============================================================

print()
print("=" * 70)
print("LOADING LATENT DATA")
print("=" * 70)


latents = np.load(
    LATENT_FILE
).astype(
    np.float32
)


family_ids = np.load(
    FAMILY_FILE
).astype(
    np.int64
)


variant_ids = np.load(
    VARIANT_FILE
).astype(
    np.int64
)


print(
    "Latent shape :",
    latents.shape
)

print(
    "Family shape :",
    family_ids.shape
)

print(
    "Variant shape:",
    variant_ids.shape
)


# ============================================================
# VALIDATION
# ============================================================

print()
print("=" * 70)
print("VALIDATING DATA")
print("=" * 70)


if latents.ndim != 2:

    raise ValueError(
        "Latent vectors must be 2-dimensional."
    )


if latents.shape[1] != LATENT_DIM:

    raise ValueError(
        f"Expected latent dimension {LATENT_DIM}, "
        f"got {latents.shape[1]}"
    )


if len(latents) != len(family_ids):

    raise ValueError(
        "Latent and family arrays are not aligned."
    )


if len(latents) != len(variant_ids):

    raise ValueError(
        "Latent and variant arrays are not aligned."
    )


if np.isnan(latents).any():

    raise ValueError(
        "Latent vectors contain NaN values."
    )


if np.isinf(latents).any():

    raise ValueError(
        "Latent vectors contain infinite values."
    )


num_samples = len(latents)

family_count = int(
    family_ids.max()
) + 1

variant_count = int(
    variant_ids.max()
) + 1


print(
    "Dataset validation: OK"
)

print(
    "Samples:",
    num_samples
)

print(
    "Latent dimensions:",
    LATENT_DIM
)

print(
    "Families:",
    family_count
)

print(
    "Variants:",
    variant_count
)


# ============================================================
# DATASET
# ============================================================

latent_tensor = torch.from_numpy(
    latents
)

family_tensor = torch.from_numpy(
    family_ids
)

variant_tensor = torch.from_numpy(
    variant_ids
)


dataset = TensorDataset(
    latent_tensor,
    family_tensor,
    variant_tensor
)


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False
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
# DISCRIMINATOR
# ============================================================

class Discriminator(nn.Module):

    def __init__(
        self,
        latent_dim,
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
            latent_dim
            + embed_dim
            + embed_dim
        )


        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.LeakyReLU(
                0.2
            ),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.LeakyReLU(
                0.2
            ),

            nn.Linear(
                hidden_dim,
                hidden_dim // 2
            ),

            nn.LeakyReLU(
                0.2
            ),

            nn.Linear(
                hidden_dim // 2,
                1
            ),

            nn.Sigmoid()
        )


    def forward(
        self,
        latents,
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
                latents,
                family_condition,
                variant_condition
            ],
            dim=1
        )


        return self.network(
            combined
        )


# ============================================================
# CREATE MODELS
# ============================================================

print()
print("=" * 70)
print("CREATING MODELS")
print("=" * 70)


generator = Generator(
    noise_dim=NOISE_DIM,
    family_count=family_count,
    variant_count=variant_count,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    output_dim=LATENT_DIM
).to(DEVICE)


discriminator = Discriminator(
    latent_dim=LATENT_DIM,
    family_count=family_count,
    variant_count=variant_count,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)


generator_parameters = sum(
    p.numel()
    for p in generator.parameters()
)


discriminator_parameters = sum(
    p.numel()
    for p in discriminator.parameters()
)


print(
    "Generator parameters     :",
    generator_parameters
)

print(
    "Discriminator parameters :",
    discriminator_parameters
)


# ============================================================
# LOSS AND OPTIMIZERS
# ============================================================

criterion = nn.BCELoss()


optimizer_G = torch.optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)


optimizer_D = torch.optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


history = []


best_g_loss = float(
    "inf"
)

best_d_loss = float(
    "inf"
)

best_epoch = 0


for epoch in range(
    1,
    EPOCHS + 1
):

    generator.train()

    discriminator.train()


    total_g_loss = 0.0

    total_d_loss = 0.0

    batches = 0


    for real_latent, families, variants in loader:

        real_latent = real_latent.to(
            DEVICE
        )

        families = families.to(
            DEVICE
        )

        variants = variants.to(
            DEVICE
        )


        batch_size = (
            real_latent.size(0)
        )


        # ====================================================
        # TRAIN DISCRIMINATOR
        # ====================================================

        optimizer_D.zero_grad()


        real_labels = torch.ones(
            batch_size,
            1,
            device=DEVICE
        )


        fake_labels = torch.zeros(
            batch_size,
            1,
            device=DEVICE
        )


        real_output = discriminator(
            real_latent,
            families,
            variants
        )


        real_loss = criterion(
            real_output,
            real_labels
        )


        noise = torch.randn(
            batch_size,
            NOISE_DIM,
            device=DEVICE
        )


        fake_latent = generator(
            noise,
            families,
            variants
        )


        fake_output = discriminator(
            fake_latent.detach(),
            families,
            variants
        )


        fake_loss = criterion(
            fake_output,
            fake_labels
        )


        d_loss = (
            real_loss
            + fake_loss
        ) / 2.0


        d_loss.backward()

        optimizer_D.step()


        # ====================================================
        # TRAIN GENERATOR
        # ====================================================

        optimizer_G.zero_grad()


        noise = torch.randn(
            batch_size,
            NOISE_DIM,
            device=DEVICE
        )


        fake_latent = generator(
            noise,
            families,
            variants
        )


        fake_output = discriminator(
            fake_latent,
            families,
            variants
        )


        g_loss = criterion(
            fake_output,
            real_labels
        )


        g_loss.backward()

        optimizer_G.step()


        total_g_loss += (
            g_loss.item()
        )

        total_d_loss += (
            d_loss.item()
        )

        batches += 1


    avg_g_loss = (
        total_g_loss / batches
    )

    avg_d_loss = (
        total_d_loss / batches
    )


    history.append(
        [
            epoch,
            avg_g_loss,
            avg_d_loss
        ]
    )


    # ========================================================
    # CHECKPOINT CRITERION
    # ========================================================
    #
    # We don't want to select a checkpoint simply because
    # generator loss is slightly lower while discriminator
    # becomes unstable.
    #
    # We therefore prefer checkpoints where both losses are
    # reasonably close to the normal GAN equilibrium (~0.693).
    #

    equilibrium_score = (
        abs(avg_g_loss - 0.693147)
        + abs(avg_d_loss - 0.693147)
    )


    if epoch == 1:

        best_score = equilibrium_score

        best_epoch = epoch

        best_g_loss = avg_g_loss

        best_d_loss = avg_d_loss

        torch.save(
            {
                "epoch": epoch,

                "generator_state_dict":
                    generator.state_dict(),

                "discriminator_state_dict":
                    discriminator.state_dict(),

                "generator_loss":
                    avg_g_loss,

                "discriminator_loss":
                    avg_d_loss,

                "latent_dim":
                    LATENT_DIM,

                "noise_dim":
                    NOISE_DIM,

                "family_count":
                    family_count,

                "variant_count":
                    variant_count,

                "embed_dim":
                    EMBED_DIM,

                "hidden_dim":
                    HIDDEN_DIM,

                "checkpoint_type":
                    "best"
            },
            os.path.join(
                OUTPUT_DIR,
                "conditional_gan_best.pth"
            )
        )

    elif equilibrium_score < best_score:

        best_score = equilibrium_score

        best_epoch = epoch

        best_g_loss = avg_g_loss

        best_d_loss = avg_d_loss


        torch.save(
            {
                "epoch": epoch,

                "generator_state_dict":
                    generator.state_dict(),

                "discriminator_state_dict":
                    discriminator.state_dict(),

                "generator_loss":
                    avg_g_loss,

                "discriminator_loss":
                    avg_d_loss,

                "latent_dim":
                    LATENT_DIM,

                "noise_dim":
                    NOISE_DIM,

                "family_count":
                    family_count,

                "variant_count":
                    variant_count,

                "embed_dim":
                    EMBED_DIM,

                "hidden_dim":
                    HIDDEN_DIM,

                "checkpoint_type":
                    "best"
            },
            os.path.join(
                OUTPUT_DIR,
                "conditional_gan_best.pth"
            )
        )


    # ========================================================
    # PRINT
    # ========================================================

    if (
        epoch == 1
        or epoch % 10 == 0
        or epoch == EPOCHS
    ):

        print(
            f"Epoch [{epoch:3d}/{EPOCHS}] | "
            f"G Loss: {avg_g_loss:.6f} | "
            f"D Loss: {avg_d_loss:.6f} | "
            f"Best Epoch: {best_epoch}"
        )


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print()
print("=" * 70)
print("SAVING FINAL MODEL")
print("=" * 70)


final_model_file = os.path.join(
    OUTPUT_DIR,
    "conditional_gan_final.pth"
)


torch.save(
    {
        "epoch": EPOCHS,

        "generator_state_dict":
            generator.state_dict(),

        "discriminator_state_dict":
            discriminator.state_dict(),

        "generator_loss":
            avg_g_loss,

        "discriminator_loss":
            avg_d_loss,

        "latent_dim":
            LATENT_DIM,

        "noise_dim":
            NOISE_DIM,

        "family_count":
            family_count,

        "variant_count":
            variant_count,

        "embed_dim":
            EMBED_DIM,

        "hidden_dim":
            HIDDEN_DIM,

        "checkpoint_type":
            "final"
    },
    final_model_file
)


print(
    "Final model saved:"
)

print(
    final_model_file
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_file = os.path.join(
    OUTPUT_DIR,
    "gan_training_history.csv"
)


with open(
    history_file,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(
        f
    )


    writer.writerow(
        [
            "epoch",
            "generator_loss",
            "discriminator_loss"
        ]
    )


    writer.writerows(
        history
    )


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config_file = os.path.join(
    OUTPUT_DIR,
    "gan_config.csv"
)


with open(
    config_file,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(
        f
    )


    writer.writerow(
        [
            "parameter",
            "value"
        ]
    )


    config = [
        ("latent_dim", LATENT_DIM),
        ("noise_dim", NOISE_DIM),
        ("embed_dim", EMBED_DIM),
        ("hidden_dim", HIDDEN_DIM),
        ("batch_size", BATCH_SIZE),
        ("learning_rate", LEARNING_RATE),
        ("epochs", EPOCHS),
        ("seed", SEED),
        ("samples", num_samples),
        ("families", family_count),
        ("variants", variant_count),
        ("best_epoch", best_epoch),
        ("best_generator_loss", best_g_loss),
        ("best_discriminator_loss", best_d_loss)
    ]


    writer.writerows(
        config
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)


print()
print(
    "Best GAN model:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "conditional_gan_best.pth"
    )
)


print()
print(
    "Best epoch:",
    best_epoch
)

print(
    "Best G loss:",
    best_g_loss
)

print(
    "Best D loss:",
    best_d_loss
)


print()
print(
    "Final model:"
)

print(
    final_model_file
)


print()
print(
    "Training history:"
)

print(
    history_file
)


print()
print(
    "Configuration:"
)

print(
    config_file
)


print()
print(
    "Samples       :",
    num_samples
)

print(
    "Latent dim    :",
    LATENT_DIM
)

print(
    "Families      :",
    family_count
)

print(
    "Variants      :",
    variant_count
)


print()
print("=" * 70)
print("DONE")
print("=" * 70)