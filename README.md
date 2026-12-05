# Phylogenetic-GAN

A Phylogenetic Guided Conditional GAN to Generate Malware


Dataset: Public Android malware dataset – AndroZoo
Generate family-specific phylogenetic trees
Extract appropriate features from APKs
Hierarchical Conditional WGAN Architecture
Decision Tree classifiers for malware detection testing


Design Approach :
Dataset Preparation:
Select primary dataset (AndroZoo)
Use the public AndroZoo Android malware dataset as the main source of samples.
Drebin already provides family labels for each malware sample (e.g., DroidKungFu, Geinimi, OpFake, FakeInstaller, Kmin, BaseBridge).
Aiming for a total of about 3,000 samples across six families
Verify Dataset correction

We adopt a Drebin-inspired static feature representation and combine it with phylogenetic analysis of Android malware families and a conditional GAN that generates realistic family- and variant-aware feature vectors


Phylogenetic Tree Construction: (For each family separately - six independent pipelines):
APK similarity computation with SIMIDROID
Input: all APKs of a single family.
SIMIDROID compares methods and code structure directly on APKs(pairwise).
Output: a similarity score matrix where entry (i,j) reflects how similar apps are
Convert similarity scores into distances - Result: a distance matrix per family suitable for clustering.
Hierarchical clustering with UPGMA:
Apply UPGMA (Unweighted Pair Group Method with Arithmetic mean) on the distance matrix
UPGMA iteratively merges the closest clusters to produce a rooted hierarchical clustering tree (dendrogram) of all samples in the family.
This tree is an approximate phylogenetic tree capturing how variants cluster based on code similarity.
Variant cluster identification via silhouette analysis:
For a range of cut thresholds on the UPGMA tree cut the dendrogram at different heights to form candidate clusterings (different numbers of clusters).
For each clustering, compute the silhouette coefficient to measure cluster quality (cohesion vs separation).
Choose the cut (and number of clusters) that maximizes the silhouette score or achieves a good quality–granularity trade‑off.
Assign every sample in the family to a variant cluster (variant set) based on this cut.


Feature Extraction for GAN Training:
Static analysis of APKs:
For each APK:
Use Drebin based features such as methods, api call, system call ,  permissions
Use OneHot for embedding vector.
Combine the family and variant embedding for the final feature vector.


SAMPLE FEATURE VECTOR :


Hierarchical Conditional GAN Architecture:
Train a single unified GAN on all families, with dual-level conditioning.
Conditioning scheme:
Family-level conditioning:
Each of the six families has an embedding vector (learned parameter).
This tells the generator “which family’s style” to emulate.
Variant-cluster-level conditioning:
Within each family, each variant cluster has its own embedding.
Embeds approximate position in the family’s phylogenetic tree

Validation and Evaluation:
Baseline detectors
Use Decision Tree classifiers as interpretable detection models
Consider multiple training sets:
Generic GAN: original samples plus synthetic samples from a GAN without any conditioning (baseline augmentation).
Family-only GAN: GAN conditioned only on family, not cluster.
Hierarchical (family + cluster) GAN: your full phylogeny-conditioned GAN.
below link properly explains how our project works
https://chatgpt.com/c/45db6926-fd70-8325-a844-d8c028e12b38

