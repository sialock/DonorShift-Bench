"""Post-hoc directional errors from held-out predictions."""
import pandas as pd

PAIR_COLUMNS = [
    "model", "true_label", "predicted_label", "n_errors", "true_class_support",
    "pooled_error_rate", "n_donors_with_error", "n_donors_with_true_class",
    "mean_donor_error_rate",
]
DONOR_COLUMNS = [
    "model", "held_out_donor", "true_label", "predicted_label", "n_errors",
    "true_class_support", "error_rate",
]


def directional_errors(predictions: pd.DataFrame):
    """Return pooled and donor-level off-diagonal confusion tables.

    Rates condition on the true class, not on all errors. The equal-donor
    rate includes zero-error donors with that true class; donors without
    that class are excluded. Inputs are one held-out prediction per cell
    and model, as produced by the LODO benchmark.
    """
    group = ["model", "held_out_donor", "true_label"]
    support = predictions.groupby(group, sort=True).size().rename("true_class_support")
    wrong = predictions.loc[predictions.true_label != predictions.predicted_label]
    if wrong.empty:
        return pd.DataFrame(columns=PAIR_COLUMNS), pd.DataFrame(columns=DONOR_COLUMNS)

    counts = (
        wrong.groupby(group + ["predicted_label"], sort=True)
        .size().rename("n_errors").reset_index()
    )
    per_donor = counts.merge(support.reset_index(), on=group, validate="many_to_one")
    per_donor["error_rate"] = per_donor.n_errors / per_donor.true_class_support

    totals = support.reset_index().groupby(["model", "true_label"], sort=True).agg(
        true_class_support=("true_class_support", "sum"),
        n_donors_with_true_class=("held_out_donor", "size"),
    ).reset_index()
    pooled = per_donor.groupby(
        ["model", "true_label", "predicted_label"], sort=True
    ).agg(
        n_errors=("n_errors", "sum"),
        n_donors_with_error=("held_out_donor", "size"),
        sum_donor_rates=("error_rate", "sum"),
    ).reset_index().merge(totals, on=["model", "true_label"], validate="many_to_one")
    pooled["pooled_error_rate"] = pooled.n_errors / pooled.true_class_support
    pooled["mean_donor_error_rate"] = (
        pooled.sum_donor_rates / pooled.n_donors_with_true_class
    )
    pooled = pooled.sort_values(
        ["model", "n_errors", "true_label", "predicted_label"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)
    return pooled[PAIR_COLUMNS], per_donor[DONOR_COLUMNS].reset_index(drop=True)
