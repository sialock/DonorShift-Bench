# Methods

## The question

How does cell-type classification change when the evaluation uses unseen donors instead of cells from donors already in training? The two protocols estimate different things, so the comparison isn't a controlled experiment that isolates the effect of donor identity.

## Leave-one-donor-out

Every donor is held out once. For each fold, all cells from the held-out donor are test data. Feature detection, ranking and model fitting use the other donors only. No information from test-donor counts or labels is used to select genes or fit the model. The outputs include one accuracy per held-out donor, along with a record of the chosen genes and training donors.

## Within-donor cell split (added in 0.2)

For each repeat, the program splits cells within each donor (default: roughly 80% training, 20% test). It attempts cell-type stratification within a donor when class counts and split sizes allow; otherwise that donor is split without stratification. A donor with only one cell stays in training. The split is deterministic for a given seed. Training and test cells are disjoint, but the donor IDs normally **overlap**, as intended.

The program fits a *new* feature selector and model on the training cells of each repeat. It saves all selected genes, the training/test donor lists, the overlapping-donor list, per-repeat cell counts and SHA-256 fingerprints of cell IDs to `random_split_manifest.json`. Test-cell predictions are stored separately.

## Preprocessing and models

The input must be raw, nonnegative, integer-like counts. Per-cell total-count normalization to 10,000 and `log1p` are applied to training and test cells separately; they do not estimate a parameter from other cells. Gene detection (minimum training cells) and the simple dispersion score `variance / (mean + 1e-8)` are calculated on the training portion only. This is **not** the Seurat or Scanpy batch-aware highly variable gene method.

The baselines use fixed settings recorded in `src/donorshift/models.py`. The optional transformer starts from random weights. Hyperparameters are not selected using the held-out donors. A tuned comparison would need a donor-grouped *inner* validation scheme.

## Reporting

- **LODO accuracy** is the arithmetic mean of donor-wise test accuracies. The worst donor is also reported.
- **Random-split accuracy** is calculated for each tested donor, averaged across those donors within a repeat, then averaged over the repeats. Its replicate SD reflects repeated splitting, not independent-patient uncertainty.
- **Gap** is random-split mean minus LODO mean. We report the sign and magnitude but **do not** interpret it as a causal estimate of leakage or as a p-value.
- Both protocols also report per-class metrics and donor-wise macro F1 for classes present in the test donor.
- LODO's donor bootstrap interval is descriptive. Random-split repeats can retest the same cells and are not independent cohorts.

The protocols usually have different training-set sizes. In the bundled 8-donor example LODO trains on 336 cells per fold, while the within-donor split trains on about 304. The result can be higher or lower under either protocol. A true controlled sensitivity analysis would need additional experimental designs beyond this MVP.

## Input and interpretation checks

A patient contributing multiple specimens must remain grouped under one donor ID. Check cell-type annotation, missing labels, class support, technical batch effects and sample selection before interpreting any differences. Previously normalized or globally batch-corrected data may invalidate leakage claims. A successful test suite verifies software behavior, not biological validity or clinical use.

The bundled example contains only synthetic cells. No real breast-cancer benchmark has been executed for this release. See [public-data notes](PUBLIC_DATA.md) for a reproducible route using Wu et al.'s GSE176078 atlas.

## Directional error analysis (v0.2.2)

For a model and true class A, the pooled A-to-B error rate is the number of
held-out cells of type A predicted as B divided by all held-out cells of
type A. The equal-donor rate averages that fraction across donors containing
A, including zero-error donors. Donors without A are excluded. Only
off-diagonal pairs with at least one error appear in the tables. The counts
use unrounded predictions from the LODO run, and the analysis does not affect
training, feature selection or hyperparameter settings. It is descriptive,
not a test of statistical significance or evidence of cell-type identity.

## Experimental methods (v0.3.0)

The optional ANOVA selector ranks eligible genes by the class F statistic computed after independent library-size normalization and log1p, using training cells and labels only. The default HVG heuristic is unchanged. The continuous Transformer uses train-only per-gene centering/scaling, gene-specific identity and expression embeddings, one attention encoder and mean pooling. It is not pretrained.

The nested command uses outer leave-one-donor-out and three grouped inner splits. ANOVA is fit again within each inner training split and the outer refit. It selects among RF, donor-balanced class count profiles and their equal-score mixture by mean inner donor accuracy, then macro F1, then fixed candidate order. The class profiles average selected-count proportions equally across donors with nonzero class-specific profiles, shrink 10% toward uniform proportions, and use a fixed effective-count score of 20. This is a heuristic, not a calibrated probabilistic expression model. Zero selected counts yield uniform count-profile scores. The procedure requires at least four donors and at least two training classes per inner split; the profiles densify selected columns. Refer to experiments/README.md for the synthetic validation limitations.
