import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\iot\Desktop\db"

MATRIX_FILE = os.path.join(
    BASE_DIR,
    "drebin_matrix.npz"
)

METADATA_FILE = os.path.join(
    BASE_DIR,
    "metadata.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "autoencoder"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

LATENT_DIM = 64

BATCH_SIZE = 64

LEARNING_RATE = 0.001

MAX_EPOCHS = 100

PATIENCE = 10

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DREBIN AUTOENCODER TRAINING")
print("=" * 70)


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.isfile(MATRIX_FILE):

    raise FileNotFoundError(
        f"\nMatrix not found:\n{MATRIX_FILE}"
    )


if not os.path.isfile(METADATA_FILE):

    raise FileNotFoundError(
        f"\nMetadata not found:\n{METADATA_FILE}"
    )


# ============================================================
# LOAD MATRIX
# ============================================================

print()
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)


X_sparse = load_npz(
    MATRIX_FILE
)


print(
    f"Matrix shape       : "
    f"{X_sparse.shape[0]} × {X_sparse.shape[1]}"
)

print(
    f"Non-zero entries   : "
    f"{X_sparse.nnz}"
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


print(
    f"Metadata rows      : "
    f"{len(metadata)}"
)


# ============================================================
# ALIGNMENT CHECK
# ============================================================

if X_sparse.shape[0] != len(metadata):

    raise ValueError(
        "\nMatrix and metadata do not have "
        "the same number of rows!\n"
        f"Matrix rows   : {X_sparse.shape[0]}\n"
        f"Metadata rows : {len(metadata)}"
    )


print(
    "Matrix / metadata alignment: OK"
)


# ============================================================
# MATRIX INFORMATION
# ============================================================

INPUT_DIM = X_sparse.shape[1]

print(
    f"Input dimension   : {INPUT_DIM}"
)

print(
    f"Latent dimension  : {LATENT_DIM}"
)


# ============================================================
# CONVERT TO DENSE
# ============================================================

print()
print("=" * 70)
print("CONVERTING MATRIX TO DENSE")
print("=" * 70)

print(
    "This is approximately "
    f"{X_sparse.shape[0] * X_sparse.shape[1] / 1e6:.1f} "
    "million values."
)


X = X_sparse.toarray().astype(
    np.float32
)


print(
    f"Dense matrix shape: {X.shape}"
)


# ============================================================
# STRATIFIED SPLIT BY FAMILY
# ============================================================

print()
print("=" * 70)
print("CREATING STRATIFIED SPLIT")
print("=" * 70)


# Find family column
columns = metadata[0].keys()

family_column = None

for column in columns:

    if column.lower().strip() == "family":

        family_column = column
        break


if family_column is None:

    raise ValueError(
        "Could not find 'family' column in metadata.csv"
    )


families = np.array(
    [
        row[family_column].strip()
        for row in metadata
    ]
)


indices = np.arange(
    len(metadata)
)


# ------------------------------------------------------------
# 70% train
# 15% validation
# 15% test
# ------------------------------------------------------------

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=families
)


temp_families = families[
    temp_idx
]


val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_families
)


print(
    f"Training samples    : "
    f"{len(train_idx)}"
)

print(
    f"Validation samples  : "
    f"{len(val_idx)}"
)

print(
    f"Test samples        : "
    f"{len(test_idx)}"
)


# ============================================================
# FAMILY DISTRIBUTION
# ============================================================

print()
print(
    "Family distribution:"
)

unique_families = sorted(
    set(families)
)


for family in unique_families:

    total = np.sum(
        families == family
    )

    train_count = np.sum(
        families[train_idx] == family
    )

    val_count = np.sum(
        families[val_idx] == family
    )

    test_count = np.sum(
        families[test_idx] == family
    )

    print(
        f"{family:20s} "
        f"total={total:4d} "
        f"train={train_count:4d} "
        f"val={val_count:4d} "
        f"test={test_count:4d}"
    )


# ============================================================
# SAVE SPLITS
# ============================================================

split_file = os.path.join(
    OUTPUT_DIR,
    "dataset_splits.npz"
)


np.savez(
    split_file,
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx
)


print()
print(
    f"Saved splits: {split_file}"
)


# ============================================================
# CREATE TENSORS
# ============================================================

X_train = torch.from_numpy(
    X[train_idx]
)

X_val = torch.from_numpy(
    X[val_idx]
)

X_test = torch.from_numpy(
    X[test_idx]
)


train_dataset = TensorDataset(
    X_train
)

val_dataset = TensorDataset(
    X_val
)

test_dataset = TensorDataset(
    X_test
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# AUTOENCODER
# ============================================================

class Autoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        latent_dim
    ):

        super().__init__()


        # ----------------------------------------------------
        # ENCODER
        # ----------------------------------------------------

        self.encoder = nn.Sequential(

            nn.Linear(
                input_dim,
                1024
            ),

            nn.ReLU(),

            nn.Linear(
                1024,
                512
            ),

            nn.ReLU(),

            nn.Linear(
                512,
                256
            ),

            nn.ReLU(),

            nn.Linear(
                256,
                latent_dim
            )
        )


        # ----------------------------------------------------
        # DECODER
        # ----------------------------------------------------

        self.decoder = nn.Sequential(

            nn.Linear(
                latent_dim,
                256
            ),

            nn.ReLU(),

            nn.Linear(
                256,
                512
            ),

            nn.ReLU(),

            nn.Linear(
                512,
                1024
            ),

            nn.ReLU(),

            nn.Linear(
                1024,
                input_dim
            )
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
# CREATE MODEL
# ============================================================

model = Autoencoder(
    INPUT_DIM,
    LATENT_DIM
).to(
    DEVICE
)


print()
print("=" * 70)
print("MODEL")
print("=" * 70)

print(
    f"Device              : {DEVICE}"
)

print(
    f"Input dimension     : {INPUT_DIM}"
)

print(
    f"Latent dimension    : {LATENT_DIM}"
)

print(
    f"Batch size          : {BATCH_SIZE}"
)

print(
    f"Learning rate       : {LEARNING_RATE}"
)

print(
    f"Maximum epochs      : {MAX_EPOCHS}"
)

print(
    f"Patience            : {PATIENCE}"
)


# ============================================================
# SPARSITY-AWARE LOSS
# ============================================================

print()
print("=" * 70)
print("CALCULATING SPARSITY-AWARE LOSS WEIGHT")
print("=" * 70)


train_positive = X_train.sum().item()

train_total = (
    X_train.shape[0] *
    X_train.shape[1]
)

train_negative = (
    train_total -
    train_positive
)


if train_positive > 0:

    POS_WEIGHT = (
        train_negative /
        train_positive
    )

else:

    POS_WEIGHT = 1.0


print(
    f"Positive entries    : "
    f"{int(train_positive)}"
)

print(
    f"Negative entries    : "
    f"{int(train_negative)}"
)

print(
    f"Calculated pos_weight: "
    f"{POS_WEIGHT:.4f}"
)


# ------------------------------------------------------------
# Clamp the weight so a few rare features don't completely
# dominate training.
# ------------------------------------------------------------

POS_WEIGHT = min(
    POS_WEIGHT,
    50.0
)


print(
    f"Used pos_weight      : "
    f"{POS_WEIGHT:.4f}"
)


# ============================================================
# LOSS FUNCTION
# ============================================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        POS_WEIGHT,
        device=DEVICE
    )
)


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def evaluate(
    model,
    loader
):

    model.eval()

    total_loss = 0.0

    total_elements = 0

    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0


    with torch.no_grad():

        for (batch,) in loader:

            batch = batch.to(
                DEVICE
            )


            logits, _ = model(
                batch
            )


            loss = criterion(
                logits,
                batch
            )


            batch_size = (
                batch.shape[0]
            )

            total_loss += (
                loss.item() *
                batch_size
            )

            total_elements += (
                batch_size
            )


            predictions = (
                torch.sigmoid(logits)
                >= 0.5
            )

            targets = (
                batch >= 0.5
            )


            true_positive += (
                (
                    predictions &
                    targets
                )
                .sum()
                .item()
            )


            false_positive += (
                (
                    predictions &
                    ~targets
                )
                .sum()
                .item()
            )


            false_negative += (
                (
                    ~predictions &
                    targets
                )
                .sum()
                .item()
            )


            true_negative += (
                (
                    ~predictions &
                    ~targets
                )
                .sum()
                .item()
            )


    avg_loss = (
        total_loss /
        total_elements
    )


    precision = (
        true_positive /
        (
            true_positive +
            false_positive +
            1e-8
        )
    )


    recall = (
        true_positive /
        (
            true_positive +
            false_negative +
            1e-8
        )
    )


    f1 = (
        2 *
        precision *
        recall /
        (
            precision +
            recall +
            1e-8
        )
    )


    accuracy = (
        (
            true_positive +
            true_negative
        )
        /
        (
            true_positive +
            true_negative +
            false_positive +
            false_negative
        )
    )


    return (
        avg_loss,
        accuracy,
        precision,
        recall,
        f1
    )


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


best_val_loss = float(
    "inf"
)

best_epoch = 0

epochs_without_improvement = 0

history = []


best_model_file = os.path.join(
    OUTPUT_DIR,
    "malware_autoencoder_best.pth"
)


for epoch in range(
    1,
    MAX_EPOCHS + 1
):


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_loss_total = 0.0

    train_samples = 0


    for (batch,) in train_loader:

        batch = batch.to(
            DEVICE
        )


        optimizer.zero_grad()


        logits, _ = model(
            batch
        )


        loss = criterion(
            logits,
            batch
        )


        loss.backward()


        optimizer.step()


        current_batch_size = (
            batch.shape[0]
        )


        train_loss_total += (
            loss.item() *
            current_batch_size
        )

        train_samples += (
            current_batch_size
        )


    train_loss = (
        train_loss_total /
        train_samples
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    (
        val_loss,
        val_accuracy,
        val_precision,
        val_recall,
        val_f1
    ) = evaluate(
        model,
        val_loader
    )


    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history.append(
        [
            epoch,
            train_loss,
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            val_f1
        ]
    )


    print(
        f"Epoch [{epoch:3d}/{MAX_EPOCHS}] "
        f"| Train Loss: {train_loss:.6f} "
        f"| Val Loss: {val_loss:.6f} "
        f"| Val F1: {val_f1:.4f}"
    )


    # --------------------------------------------------------
    # EARLY STOPPING BASED ON VALIDATION LOSS
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch

        epochs_without_improvement = 0


        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "input_dim":
                    INPUT_DIM,

                "latent_dim":
                    LATENT_DIM,

                "epoch":
                    epoch,

                "val_loss":
                    val_loss,

                "pos_weight":
                    POS_WEIGHT
            },
            best_model_file
        )


        print(
            "                 ✓ Best model saved"
        )


    else:

        epochs_without_improvement += 1


    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print()
        print(
            "Early stopping triggered."
        )

        print(
            f"No validation improvement "
            f"for {PATIENCE} epochs."
        )

        break


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_file = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)


with open(
    history_file,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(
        f
    )

    writer.writerow(
        [
            "epoch",
            "train_loss",
            "val_loss",
            "val_accuracy",
            "val_precision",
            "val_recall",
            "val_f1"
        ]
    )


    writer.writerows(
        history
    )


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)


checkpoint = torch.load(
    best_model_file,
    map_location=DEVICE,
    weights_only=False
)


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)


model.eval()


print(
    f"Best epoch          : "
    f"{checkpoint['epoch']}"
)

print(
    f"Best validation loss: "
    f"{checkpoint['val_loss']:.6f}"
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


(
    test_loss,
    test_accuracy,
    test_precision,
    test_recall,
    test_f1
) = evaluate(
    model,
    test_loader
)


print(
    f"Test loss           : "
    f"{test_loss:.6f}"
)

print(
    f"Test reconstruction accuracy : "
    f"{test_accuracy:.6f}"
)

print(
    f"Test precision      : "
    f"{test_precision:.6f}"
)

print(
    f"Test recall         : "
    f"{test_recall:.6f}"
)

print(
    f"Test F1             : "
    f"{test_f1:.6f}"
)


# ============================================================
# SAVE TEST RESULTS
# ============================================================

results_file = os.path.join(
    OUTPUT_DIR,
    "test_results.csv"
)


with open(
    results_file,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(
        f
    )

    writer.writerow(
        [
            "test_loss",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1"
        ]
    )

    writer.writerow(
        [
            test_loss,
            test_accuracy,
            test_precision,
            test_recall,
            test_f1
        ]
    )


# ============================================================
# SAVE MODEL CONFIGURATION
# ============================================================

config_file = os.path.join(
    OUTPUT_DIR,
    "model_config.csv"
)


with open(
    config_file,
    "w",
    encoding="utf-8",
    newline=""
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

    writer.writerow(
        [
            "input_dimension",
            INPUT_DIM
        ]
    )

    writer.writerow(
        [
            "latent_dimension",
            LATENT_DIM
        ]
    )

    writer.writerow(
        [
            "batch_size",
            BATCH_SIZE
        ]
    )

    writer.writerow(
        [
            "learning_rate",
            LEARNING_RATE
        ]
    )

    writer.writerow(
        [
            "max_epochs",
            MAX_EPOCHS
        ]
    )

    writer.writerow(
        [
            "patience",
            PATIENCE
        ]
    )

    writer.writerow(
        [
            "random_seed",
            RANDOM_SEED
        ]
    )

    writer.writerow(
        [
            "pos_weight",
            POS_WEIGHT
        ]
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)


print(
    f"Best model saved    : "
    f"{best_model_file}"
)

print(
    f"Training history    : "
    f"{history_file}"
)

print(
    f"Dataset splits      : "
    f"{split_file}"
)

print(
    f"Test results        : "
    f"{results_file}"
)

print(
    f"Model configuration : "
    f"{config_file}"
)

print()
print(
    f"Input dimension     : {INPUT_DIM}"
)

print(
    f"Latent dimension    : {LATENT_DIM}"
)

print(
    f"Best epoch          : {best_epoch}"
)

print(
    "=" * 70
)
print("DONE")
print("=" * 70)