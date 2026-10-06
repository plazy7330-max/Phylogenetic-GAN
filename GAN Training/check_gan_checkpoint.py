import os
import torch

MODEL_FILE = r"C:\Users\iot\Desktop\db\gan_dataset\cgan\conditional_gan_best.pth"

print("=" * 70)
print("GAN CHECKPOINT INSPECTION")
print("=" * 70)

if not os.path.isfile(MODEL_FILE):
    raise FileNotFoundError(MODEL_FILE)

print()
print("File:")
print(MODEL_FILE)

print()
print("File size:")
print(f"{os.path.getsize(MODEL_FILE):,} bytes")

print()
print("=" * 70)
print("LOADING CHECKPOINT")
print("=" * 70)

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu"
)

print()
print("Checkpoint type:")
print(type(checkpoint))

if isinstance(checkpoint, dict):

    print()
    print("Checkpoint keys:")

    for key in checkpoint.keys():
        print("  ", key)

    print()
    print("=" * 70)
    print("CHECKPOINT INFORMATION")
    print("=" * 70)

    for key in [
        "epoch",
        "best_epoch",
        "best_g_loss",
        "best_d_loss",
        "g_loss",
        "d_loss",
        "family_count",
        "variant_count",
        "latent_dim",
        "noise_dim",
        "embed_dim",
        "hidden_dim"
    ]:

        if key in checkpoint:
            print(
                f"{key:20s}: {checkpoint[key]}"
            )

    print()
    print("=" * 70)
    print("MODEL WEIGHTS")
    print("=" * 70)

    if "generator_state_dict" in checkpoint:

        g = checkpoint["generator_state_dict"]

        print(
            "Generator parameters:",
            len(g)
        )

        total_g = 0

        for name, tensor in g.items():

            total_g += tensor.numel()

        print(
            "Generator values    :",
            total_g
        )

    else:

        print(
            "WARNING: generator_state_dict not found"
        )


    if "discriminator_state_dict" in checkpoint:

        d = checkpoint["discriminator_state_dict"]

        print(
            "Discriminator parameters:",
            len(d)
        )

        total_d = 0

        for name, tensor in d.items():

            total_d += tensor.numel()

        print(
            "Discriminator values    :",
            total_d
        )

    else:

        print(
            "WARNING: discriminator_state_dict not found"
        )


    print()
    print("=" * 70)
    print("FIRST GENERATOR WEIGHTS")
    print("=" * 70)

    if "generator_state_dict" in checkpoint:

        g = checkpoint["generator_state_dict"]

        count = 0

        for name, tensor in g.items():

            print(
                f"{name:40s}",
                "shape=",
                tuple(tensor.shape)
            )

            count += 1

            if count >= 5:
                break


else:

    print()
    print(
        "WARNING: checkpoint is not a dictionary."
    )


print()
print("=" * 70)
print("DONE")
print("=" * 70)