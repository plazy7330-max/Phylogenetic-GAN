# Results: Conditional GAN on Drebin Malware Features

Results from one full run of the GAN Training pipeline (data preparation → autoencoder → conditional GAN → decoding and evaluation). All numbers below come from the CSV and TXT outputs in this folder.

**Summary:** The pipeline ran end to end. The GAN trained stably and its outputs resemble real data (nearest-real Jaccard 0.68, feature-frequency correlation 0.93). It only reproduces about 810 of the 3827 real features, some families (GinMaster, Plankton) are poorly modelled, and the autoencoder's decoder over-predicts features.

---

## 1. Dataset

### Full dataset
| Item | Value |
|---|---|
| APKs | 3475 |
| Features (vocabulary) | 7942 |
| Matrix | 3475 × 7942, 212,808 non-zeros, 99.23% sparse |
| Features per APK | min 8, median 52, mean 61.2, max 314 |
| Variants (family/cluster combinations) | 993 |
| APKs with a variant / without | 3047 / 428 |
| Singleton variants (1 APK) | 740 (74.5% of variants) |

| Family | APKs | Variants | Unlabelled APKs |
|---|---|---|---|
| BaseBridge | 328 | 55 | 45 |
| DroidKungFu | 663 | 140 | 95 |
| FakeInstaller | 924 | 73 | 115 |
| GinMaster | 339 | 163 | 35 |
| Opfake | 599 | 149 | 74 |
| Plankton | 622 | 413 | 64 |

**Feature types in the vocabulary:** url 3394, activity 2306, service_receiver 1650, intent 191, permission 181, api_call 101, call 48, real_permission 33, feature 19, provider 19.

### GAN subset (variants with ≥ 6 APKs)
Choosing the minimum variant size of 6 leaves 75 variants and 1839 APKs. It excludes 918 variants and 1208 APKs (about 35% of the data).

| Family | APKs | Variants |
|---|---|---|
| FakeInstaller | 725 | 16 |
| DroidKungFu | 371 | 28 |
| Opfake | 370 | 18 |
| BaseBridge | 220 | 2 |
| Plankton | 78 | 6 |
| GinMaster | 75 | 5 |

The subset is heavily imbalanced: FakeInstaller has about 10 times as many APKs as GinMaster, and BaseBridge has only 2 variants.

---

## 2. Autoencoder (7942 → 64 → 7942)

Settings: latent 64, batch 64, lr 0.001, max 100 epochs, patience 10, `pos_weight` 50 (the cap), seed 42.

| Item | Value |
|---|---|
| Epochs run | 16 (early stopping) |
| Best epoch (lowest val loss) | 6, val loss 0.1885 |
| Test loss | 0.1726 |
| Test accuracy | 0.9769 |
| Test precision | 0.2413 |
| Test recall | 0.9339 |
| Test F1 | 0.3835 |

**Reading:** it reconstructs almost every real feature (recall 0.93) but also switches on many that aren't there (precision 0.24). This is consistent with `pos_weight` hitting its cap. Validation F1 kept improving after epoch 6 (0.38 → 0.49 by epoch 15), but the checkpoint was chosen by validation loss.

---

## 3. Conditional GAN (64-d latent space)

Settings: noise 64, embedding 16, hidden 128, batch 64, lr 0.0002, 300 epochs, seed 42. 1839 samples, 6 families, 75 variants.

| Item | Value |
|---|---|
| Best epoch (losses closest to ln 2) | 206 |
| G loss / D loss at best epoch | 0.707 / 0.688 |
| G loss / D loss at epoch 300 | 0.721 / 0.685 |

Training was stable: from about epoch 100 the losses stayed near 0.69, so neither network won outright. This does not by itself show the samples are good.

100 samples were generated for each of the 75 variants, giving 7500 generated samples:

| Family | Real | Generated |
|---|---|---|
| BaseBridge | 220 | 200 |
| DroidKungFu | 371 | 2800 |
| FakeInstaller | 725 | 1600 |
| GinMaster | 75 | 500 |
| Opfake | 370 | 1800 |
| Plankton | 78 | 600 |

Generation is 100 per variant, so families with many variants (DroidKungFu has 28) produce the most samples.

---

## 4. Decoder threshold

The generated latents are decoded to probabilities and turned into binary features with a threshold. Mean features per generated sample, by threshold:

| Threshold | Generated mean | Generated median |
|---|---|---|
| 0.01 | 1246.3 | 871 |
| 0.30 | 324.3 | 276 |
| 0.50 | 220.5 | 196 |
| 0.70 | 150.4 | 131 |
| 0.80 | 121.2 | 119 |
| **0.90 (best tested)** | **87.7** | **83** |

Real mean features per sample: 52.4 (threshold script's reference) and 56.7 (GAN subset used in the quality analysis).

**Reading:** the best threshold, 0.9, is the top of the tested range and generated vectors are still too dense. The real best value is probably higher. All later quality results use threshold 0.9.

---

## 5. Quality of the generated data

| Metric | Value |
|---|---|
| Real / generated samples | 1839 / 7500 |
| Mean features per sample, real / generated | 56.7 / 87.7 |
| Median features per sample, real / generated | 48 / 83 |
| Nearest-real Jaccard (mean / median) | 0.678 / 0.684 |
| Nearest-real cosine (mean / median) | 0.805 / 0.814 |
| Feature-frequency correlation | 0.926 |
| Feature-frequency MAE | 0.0063 |
| Real features used / generated features used | 3827 / 810 |
| Common features | 622 |
| Real-only features | 3205 |
| Generated-only features (not in real subset) | 188 |
| Feature coverage | 16.3% |

### Per family

| Family | Real mean features | Generated mean features | Nearest-real Jaccard | Mean quality score |
|---|---|---|---|---|
| Plankton | 75.1 | 184.0 | 0.566 | 0.625 |
| DroidKungFu | 85.3 | 114.5 | 0.594 | 0.600 |
| FakeInstaller | 50.3 | 39.1 | 0.600 | 0.555 |
| BaseBridge | 58.1 | 95.8 | 0.550 | 0.519 |
| Opfake | 41.7 | 30.2 | 0.448 | 0.482 |
| GinMaster | 28.7 | 180.3 | 0.318 | 0.464 |

- **GinMaster** is the weakest family. It has the fewest real samples, and its generated vectors have about 6 times too many features.
- **Plankton** is also overshooting (75 real vs 184 generated features).
- **FakeInstaller and Opfake** are slightly too sparse.

### Per condition (75 variants)

| Diagnosis | Conditions |
|---|---|
| GOOD | 5 |
| LOW QUALITY | 9 |
| MODERATE COLLAPSE | 22 |
| HIGH COLLAPSE | 18 |
| SEVERE COLLAPSE | 21 |

Mean conditional quality score: 0.553. The five GOOD conditions are all DroidKungFu or Plankton variants.

---

## 6. Mode collapse

| Metric | Generated | Real |
|---|---|---|
| Unique vectors | 1515 / 7500 | 365 / 1839 |
| Duplicate percentage | 79.8% | 80.2% |
| Largest single mode | 1076 samples (14.3%) | – |
| Mean pairwise Jaccard | 0.334 | – |
| Script diagnosis | MODERATE MODE COLLAPSE (score 0.47) | – |

| Family | Generated unique / total | Largest mode | Real duplicate % |
|---|---|---|---|
| BaseBridge | 24 / 200 | 40.0% | 96.8% |
| DroidKungFu | 714 / 2800 | 7.2% | 56.9% |
| FakeInstaller | 86 / 1600 | 25.0% | 96.4% |
| GinMaster | 195 / 500 | 8.2% | 6.7% |
| Opfake | 221 / 1800 | 54.4% | 87.3% |
| Plankton | 288 / 600 | 4.8% | 29.5% |

**Reading:**
- **The real data is already highly duplicated.** There are only 365 unique vectors among 1839 real APKs. So most of the 79.8% duplicates are inherited from the data and are not necessarily a GAN failure.
- **Over-flagging:** 21 of the 39 HIGH/SEVERE collapse conditions have zero entropy in the real data too (for example FakeInstaller variants 36, 38, 39 and 40). The GAN is reproducing identical real variants.
- **Real collapse:** Opfake is the clearest case. 980 of 1800 samples are one 17-feature vector, while the real median is 36. FakeInstaller also has 400 of 1600 samples as one vector.
- **GinMaster** is the opposite: its real data has few duplicates (6.7%) and the generator produces diverse but unrealistic samples.

---

## 7. Known issues

1. **Decoder over-predicts features** (autoencoder precision 0.24, best threshold at the edge of the tested range). Extend the thresholds above 0.9 and/or retrain the autoencoder with a smaller `pos_weight`.
2. **`generate_all_gan_latents.py` uses `LeakyReLU(0.2)`** in its Generator, but training uses `ReLU`. Files in `gan_dataset/generated_all/` don't match the trained model. The evaluation results above are not affected, since `evaluate_cgan.py` correctly uses `ReLU`.
3. **GAN checkpoint selection** is by loss balance (closest to ln 2), not by sample quality.
4. **Autoencoder checkpoint selection** is by validation loss, although F1 kept improving after the chosen epoch.
5. **Poor coverage:** the GAN produces 810 of the 3827 real features and 188 features that never occur in the real subset.
6. **Cleanup:** `gan_dataset\generated_all\e` is a stray 0-byte file. `decoded_probabilities.npy` and `decoded_raw_output.npy` (238 MB each) are duplicated across folders.
7. **Not evaluated:** these metrics measure similarity to real data. They do not test whether the synthetic data improves a malware classifier. A downstream train-on-synthetic, test-on-real experiment is still needed.

---

## 8. Output files

| Folder / file | Contents |
|---|---|
| `metadata.csv`, `matrix_row_order.csv` | APK → family → variant mapping, matrix row order |
| `drebin_matrix.npz`, `drebin_vocabulary.txt`, `matrix_report.txt` | Sparse feature matrix, vocabulary, build log |
| `variant_analysis.txt`, `variant_statistics.csv` | Variant counts by family and size |
| `variant_size_report.txt`, `variant_size_statistics.csv` | Size categories and threshold analysis |
| `autoencoder/` | `training_history.csv`, `test_results.csv`, `model_config.csv`, model checkpoint, data splits |
| `gan_dataset/` | GAN subset matrix, family and variant IDs, one-hot encodings, vocabularies, `latent_vectors.npy`, `gan_metadata.csv`, `latent_metadata.csv` |
| `gan_dataset/cgan/` | `gan_training_history.csv`, `gan_config.csv`, best and final GAN checkpoints |
| `gan_dataset/generated/`, `generated_all/` | Generated latent vectors (single condition / all variants) and `generation_summary.csv` |
| `cgan/evaluation/threshold_analysis/` | `decoder_threshold_results.csv`, decoded outputs at the best threshold |
| `cgan/evaluation/decoded/` | Decoded features and variant feature summary |
| `cgan/evaluation/feature_analysis/` | Real vs generated feature frequency, family and variant distributions |
| `cgan/evaluation/quality_analysis/` | `quality_summary.csv`, family and variant quality, per-sample quality |
| `cgan/evaluation/conditional_quality/` | Per-condition quality, best, lowest-quality and most-collapsed conditions |
| `cgan/evaluation/mode_collapse/` | Mode-collapse summary, per family and variant, top modes |
