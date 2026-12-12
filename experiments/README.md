# Experimental validation

This directory records the synthetic development experiments for v0.3.0. No patient data are included.

## Nested model selection

The five cohorts use seeds 2001–2005, six donors per cohort, 40 cells per donor, 64 input genes, four classes, and 48 selected genes. All four classes are present in every simulated donor by construction. The scenarios cover a reference condition, donor-specific scaling, artificial dropout, class imbalance and a combination with weaker markers. These are fresh simulations from the same generator family, not independent biological cohorts.

After installing the package, reproduce the five cohorts with:

```bash
python experiments/reproduce_nested.py --output results/nested_synthetic
```

See the archived plan, aggregate scores, per-scenario scores, audit summary and software versions in results/. The original development environment used Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and SciPy 1.17.0; numerical differences between versions are possible. The experiment trained candidates using three grouped inner splits for each of 30 outer LODO folds. Nested selection improved mean donor accuracy by 4.08 percentage points versus RF + ANOVA, but two individual donors became worse. The descriptive paired cohort-resampling interval was 1.50–7.42 points; five deliberately different simulated scenarios cannot establish a population confidence interval.

## Earlier Transformer ablation

results/ablation_summary.csv is the recorded summary from ten separate synthetic cohorts (seeds 1001–1010; two per scenario), 60 donor folds and 2,400 cells. The continuous Transformer with ANOVA reached 67.79% mean donor accuracy versus 21.71% for the original Transformer with HVG. RF with ANOVA reached 87.58%. These are experimental snapshots, not results from rerunning the packaged release on patient data. The nested experiment did not include Transformer.

## Boundaries

The model family, fixed hyperparameters and artificial marker generator were developed using synthetic experiments. No real cohort has been evaluated for the new features. No open-set recognition, clinically calibrated probabilities or prospective performance is established. The H5AD loader supports raw counts, but large-cohort memory use and real metadata have not been validated for the new methods. Use a held-out biological cohort before selecting a model for research conclusions. Original baseline results remain historical snapshots.
