# GAN Training: Conditional GAN for Drebin Malware Features

A pipeline that generates synthetic Android-malware feature data from the Drebin dataset, conditioned on malware **family** and **variant**.

Each APK is represented as a 7942-dimensional binary feature vector. An autoencoder compresses these to 64 dimensions, a conditional GAN learns to generate 64-d vectors for a chosen family/variant, and the autoencoder's decoder turns the generated vectors back into Drebin features. Analysis scripts then check how close the synthetic data is to the real data. The goal is to augment small malware variants for detector training.

> **Note on sample outputs:** The sample outputs below are *illustrative*, written in each script's print format. Only these values come from the code itself: 7942 features, 1839 GAN samples, 6 families and 75 variants. Every other number is a placeholder and will differ in your runs.

---

## Setup

**Requirements:** Python 3, `numpy`, `scipy`, `pandas`, `scikit-learn`, `torch`

```bash
pip install numpy scipy pandas scikit-learn torch
```

**Paths:** every script uses a hardcoded base directory. Edit `BASE_DIR` at the top of each script before running:

```python
BASE_DIR = r"C:\Users\iot\Desktop\db"
```

**Expected input layout:**

```
db/
├── features/        # one folder per family, one feature file per APK
│   ├── BaseBridge/
│   ├── DroidKungFu/
│   ├── FakeInstaller/
│   ├── GinMaster/
│   ├── Opfake/
│   └── Plankton/
└── clusters/        # variant cluster .txt files per family
    ├── clusters_bb/  clusters_dkf/  clusters_fi/
    └── clusters_gm/  clusters_of/   clusters_plk/
```

---

## Pipeline

```
build_metadata → build_drebin_matrix → analyze_varients / analyze_varient_sizes
   → prepare_gan_dataset → train_autoencoder → extract_gan_latents → check_gan_dataset
   → train_conditional_gan → check_gan_checkpoint
   → evaluate_cgan (or generate_gan_latents / generate_all_gan_latents)
   → analyze_decoder_threshhold → decode_generated_latents
   → compare_generated_features / evaluate_generated_quality
     / analyze_conditional_quality / analyze_gan_mode_collapse
```

| Stage | Scripts |
|---|---|
| 1. Data preparation | `build_metadata`, `build_drebin_matrix`, `analyze_varients`, `analyze_varient_sizes`, `prepare_gan_dataset` |
| 2. Autoencoder | `train_autoencoder`, `extract_gan_latents`, `check_gan_dataset` |
| 3. GAN training and generation | `train_conditional_gan`, `check_gan_checkpoint`, `generate_gan_latents`, `generate_all_gan_latents`, `evaluate_cgan` |
| 4. Decoding and evaluation | `analyze_decoder_threshhold`, `decode_generated_latents`, `compare_generated_features`, `evaluate_generated_quality`, `analyze_conditional_quality`, `analyze_gan_mode_collapse` |

---

## 1. Data preparation

### `build_metadata.py`
Scans `features/<Family>/` for the 6 families and reads the variant cluster `.txt` files in `clusters/`. It matches each APK to its variant, warns on family mismatches or duplicates, and writes `metadata.csv` (`filename, family, variant, feature_file`). APKs with no variant are kept with a blank variant.

```
CURRENT DATASET
Total current APKs: 2480
BaseBridge          : 330
DroidKungFu         : 667
...
MATCH SUMMARY
Successfully matched       : 1912
Current APKs without variant: 568
Cluster APKs not in features: 41
Created: C:\Users\iot\Desktop\db\metadata.csv
```

### `build_drebin_matrix.py`
Reads each APK's feature file (one feature per line, e.g. `permission::...`) in `metadata.csv` order. It builds a vocabulary of all unique features and saves a sparse binary matrix. Outputs: `drebin_matrix.npz`, `drebin_vocabulary.txt`, `matrix_row_order.csv`. It stops if any metadata APK has no feature file.

```
Unique features: 7942
Matrix shape       : 2480 × 7942
Sparsity           : 99.41%
Mean features/APK  : 46.8
Matrix verification: OK
Total family/variant combinations: 112
```

### `analyze_varients.py`
Analyses `metadata.csv` for variant statistics: family summary, variant size distribution, smallest and largest variants, and variants per family. Outputs: `variant_analysis.txt`, `variant_statistics.csv`.

```
FAMILY SUMMARY
DroidKungFu   APKs: 667   Variants: 24
VARIANTS WITH FEWEST SAMPLES
Opfake / variant_k    1
```

### `analyze_varient_sizes.py`
Focused on choosing a minimum variant size. It buckets variants by size (1, 2–5, 6–10 and so on) and shows how many variants and APKs survive at each cutoff. Outputs: `variant_size_report.txt`, `variant_size_statistics.csv`.

```
THRESHOLD ANALYSIS
Threshold >=  2: 98 variants, 2391 APKs
Threshold >=  6: 75 variants, 2210 APKs
Threshold >= 10: 51 variants, 1987 APKs
```

### `prepare_gan_dataset.py`
Keeps only APKs that have a family and a variant with at least `MIN_VARIANT_SAMPLES = 6` members. Variants are keyed as `(family, variant)` so identical names in different families don't collide. Writes `gan_dataset/` containing `gan_drebin_matrix.npz`, `family_ids.npy`, `variant_ids.npy`, one-hot encodings, vocabulary CSVs and `gan_metadata.csv`.

```
Usable variants: 75     Variants excluded: 37
Selected APKs: 1839
GAN matrix shape: (1839, 7942)
BaseBridge           -> 0
DroidKungFu          -> 1
...
Family one-hot validation: OK
```

---

## 2. Autoencoder

### `train_autoencoder.py`
Trains a 7942→1024→512→256→64 encoder with a mirrored decoder on the full `drebin_matrix.npz`.

- 70/15/15 train/val/test split, stratified by family
- `BCEWithLogitsLoss` with `pos_weight` (capped at 50) to handle sparsity
- Adam, lr 1e-3, batch size 64, early stopping with patience 10

Outputs: `autoencoder/malware_autoencoder_best.pth`, `dataset_splits.npz`, `training_history.csv`, `test_results.csv`, `model_config.csv`.

```
Calculated pos_weight: 169.4  ->  Used pos_weight: 50.0
Epoch [  1/100] | Train Loss: 0.9120 | Val Loss: 0.5033 | Val F1: 0.4120
                 ✓ Best model saved
...
Early stopping triggered.
Test loss: 0.1184   Test precision: 0.81   Test recall: 0.88   Test F1: 0.84
```

### `extract_gan_latents.py`
Loads the trained autoencoder and runs only the encoder on the GAN matrix to get a 64-d latent vector per APK. It checks for NaN/inf and prints family and variant distributions. `INPUT_DIM = 7942` is hardcoded and checked against the matrix. Outputs: `gan_dataset/latent_vectors.npy`, `latent_metadata.csv`.

```
Latent shape : (1839, 64)
Min -9.31  Max 11.02  Mean 0.07  Std 2.41
Latent vector validation: OK
Family ID  0:  212 APKs
Number of variants: 75   Min 6   Max 301   Median 14
```

### `check_gan_dataset.py`
Sanity check before GAN training. It verifies that latents, family IDs, variant IDs and metadata are aligned, 2-D, 64-wide and free of NaN/inf. It confirms each variant belongs to exactly one family and prints variant size categories. Output: `gan_conditioning_data.csv`.

```
Latent / family / variant alignment: OK
Variant/family consistency: OK
VARIANT SIZE CATEGORIES   6-10: 31 | 11-20: 19 | 21-50: 15 ...
```

---

## 3. GAN training and generation

### `train_conditional_gan.py`
Trains a conditional GAN in the 64-d latent space.

- Family and variant embeddings (16-d each) are concatenated with the noise (generator) or the latent vector (discriminator)
- 300 epochs, Adam lr 2e-4 (β = 0.5, 0.999), BCE loss, batch size 64
- The "best" checkpoint is the epoch where both losses are closest to ln 2 ≈ 0.693

Outputs in `gan_dataset/cgan/`: `conditional_gan_best.pth`, `conditional_gan_final.pth`, `gan_training_history.csv`, `gan_config.csv`.

```
Generator parameters     : 62,384
Discriminator parameters : 49,857
Epoch [  1/300] | G Loss: 0.7312 | D Loss: 0.6905 | Best Epoch: 1
Epoch [ 10/300] | G Loss: 0.8120 | D Loss: 0.6411 | Best Epoch: 4
...
Epoch [300/300] | G Loss: 1.0233 | D Loss: 0.5602 | Best Epoch: 87
```

### `check_gan_checkpoint.py`
Diagnostic only. Opens `conditional_gan_best.pth` and prints its keys, epoch, losses, family/variant counts, parameter counts, and the first few generator weight tensors.

```
Checkpoint keys: epoch, generator_state_dict, discriminator_state_dict, ...
epoch: 87   family_count: 6   variant_count: 75
Generator parameters: 62,384
```

### `generate_gan_latents.py`
Generates 100 latent vectors for a single condition. Set `FAMILY_ID` and `VARIANT_ID` at the top (defaults 0 and 0). It validates the range and checks for NaN/inf. Outputs: `generated/family_0_variant_0_latent.npy` and `.csv`.

```
Family ID: 0   Variant ID: 0   Samples: 100
Shape: (100, 64)   Mean: 0.12   Std: 2.2
Validation: OK
```

### `generate_all_gan_latents.py`
Same as above but for **every** variant: 100 samples each. Outputs in `gan_dataset/generated_all/`: per-variant `.npy`/`.csv`, `all_generated_latents.npy`, `all_generated_metadata.csv`, `generation_summary.csv`.

```
[01/75] Family 0 | Variant 0 | Real APKs: 14
  Generated: 100   Mean: 0.094   Std: 2.31
...
Combined shape: (7500, 64)
Sample count: OK
```

### `evaluate_cgan.py`
Loads the best checkpoint, generates 100 samples per variant, and compares them to the real latent statistics. It also runs a conditioning check on whether outputs for different conditions differ. Outputs in `cgan/evaluation/`: `generated_latents.npy`, `generated_family_ids.npy`, `generated_variant_ids.npy`, `generated_latents.csv`.

```
REAL LATENT STATISTICS   Mean 0.07  Std 2.41
GENERATED   Shape: (7500, 64)  Mean 0.11  Std 2.18
CONDITIONING CHECK  ...
```

---

## 4. Decoding and evaluation

### `analyze_decoder_threshhold.py`
Decodes the generated latents with the autoencoder decoder and tries a range of probability thresholds. For each one it compares generated feature counts to real ones (overall, per family and per variant), then picks the best. Outputs in `evaluation/threshold_analysis/`: `decoder_threshold_results.csv`, `decoded_raw_output.npy`, `decoded_probabilities.npy`, `generated_features_best_threshold.npy`.

```
threshold  mean_feats  real_mean  gap
0.300         212.4      46.8     165.6
0.500          61.2      46.8      14.4
0.700          38.9      46.8       7.9
Best threshold : 0.700
```

### `decode_generated_latents.py`
Decodes the generated latents at a fixed 0.5 threshold into multi-hot Drebin features. Warns if any sample ends up with no features. Outputs: `decoded_feature_probabilities.npy`, `decoded_feature_matrix.npy`, `generated_features.csv`, `decoded_metadata.csv`, `variant_feature_summary.csv`. Use `analyze_decoder_threshhold.py` if you want a tuned threshold.

```
Threshold: 0.5   Decoded matrix: (7500, 7942)
Mean features/sample: 61.2
GENERATED FEATURE SUMMARY BY FAMILY ...
```

### `compare_generated_features.py`
Compares real and generated features: family and variant distributions, per-feature frequency (real vs generated), and features unique to or missing from the generated data, by vocabulary name. Outputs: `feature_frequency_comparison.csv`, `family_distribution.csv`, `variant_distribution.csv`, `generated_binary_features.npy`.

```
Real features used: 7942   Generated features used: 1873
Top frequency gaps: permission::...READ_PHONE_STATE  real 0.91 gen 0.42
```

### `evaluate_generated_quality.py`
Scores each generated sample against the real data using nearest-real-neighbour Jaccard, cosine and Hamming similarity. Aggregates by sample, family and variant. Outputs: `generated_sample_quality.csv`, `family_quality.csv`, `variant_quality.csv`, `feature_frequency_comparison.csv`, `quality_summary.csv`.

```
Nearest-real Jaccard   mean 0.58  median 0.61  min 0.12  max 0.97
Nearest-real cosine    mean 0.72
```

### `analyze_conditional_quality.py`
The most detailed per-condition check. For each family and variant it computes unique counts, duplicate percentage, largest mode, binary entropy, within-condition pairwise Jaccard, and nearest-real-sample similarity for the same condition. At most 100 rows are sampled for the pairwise parts (seed 42). Shows whether the GAN actually produces family-specific and variant-specific data.

```
Family DroidKungFu  generated 1200  unique 1143  duplicates 4.8%
  pair Jaccard 0.64   nearest-real Jaccard 0.59   feature-vocab Jaccard 0.71
```

### `analyze_gan_mode_collapse.py`
Checks for mode collapse by comparing the generated data against the real data on unique-sample ratio, duplicate statistics, pairwise Jaccard (up to 5000 sampled pairs), feature entropy and the most common repeated generated vectors. Works overall, per family and per variant. Outputs: `mode_collapse_summary.csv`, `family_mode_collapse.csv`, `variant_mode_collapse.csv`, `top_generated_modes.csv`, `feature_frequency_difference.csv`.

```
Pairs analyzed : 5000
Generated pairwise Jaccard mean 0.81   (real 0.42)
Unique samples: 1,204 / 7,500 (16%)
-> high generated similarity suggests mode collapse
```

---

## Known issues and notes

- **Activation mismatch in `generate_all_gan_latents.py`:** its `Generator` uses `LeakyReLU(0.2)`, but `train_conditional_gan.py` and `generate_gan_latents.py` use `ReLU`. The weights load without error, but the outputs won't match the trained model. Change it to `nn.ReLU()` to match training.
- **Checkpoint selection:** `train_conditional_gan.py` picks the "best" epoch by how close the losses are to ln 2, not by sample quality. Verify with the evaluation scripts.
- **Autoencoder training data:** `train_autoencoder.py` trains on every APK in `drebin_matrix.npz`, including those with no variant. The GAN uses only the filtered subset.
- **Windows-only path in one script:** `analyze_gan_mode_collapse.py` builds paths with backslashes (`r"gan_dataset\..."`), so it only works on Windows as written.
- **Hardcoded paths:** update `BASE_DIR` in every script (see Setup).
- **Filename spelling:** `analyze_varients.py`, `analyze_varient_sizes.py` and `analyze_decoder_threshhold.py` are misspelled. This only matters if something imports them.
