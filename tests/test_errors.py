import pandas as pd
import pytest

from donorshift.errors import directional_errors, PAIR_COLUMNS, DONOR_COLUMNS


def test_directional_rates_include_zero_error_donors():
    # A occurs in three donors, with 1/2, 0/8 and 1/1 A-to-B errors.
    # A fourth donor has no A and must not enter the denominator.
    data = pd.DataFrame(
        [('m', 'd1', 'A', 'B'), ('m', 'd1', 'A', 'A')]
        + [('m', 'd2', 'A', 'A')] * 8
        + [('m', 'd3', 'A', 'B'), ('m', 'd4', 'B', 'A')]
        + [('other', 'd1', 'A', 'A')],
        columns=['model', 'held_out_donor', 'true_label', 'predicted_label'],
    )
    pairs, donors = directional_errors(data)
    row = pairs.loc[(pairs.true_label == 'A') & (pairs.predicted_label == 'B')].iloc[0]
    assert row.n_errors == 2
    assert row.true_class_support == 11
    assert row.pooled_error_rate == pytest.approx(2 / 11)
    assert row.mean_donor_error_rate == pytest.approx(0.5)
    assert row.n_donors_with_error == 2
    assert row.n_donors_with_true_class == 3
    assert len(pairs) == 2
    assert set(donors.held_out_donor) == {'d1', 'd3', 'd4'}
    assert pairs.n_errors.sum() == 3
    pd.testing.assert_frame_equal(pairs, directional_errors(data.iloc[::-1])[0])


def test_perfect_predictions_have_stable_empty_schema():
    data = pd.DataFrame(
        [('m', 'd', 'A', 'A')],
        columns=['model', 'held_out_donor', 'true_label', 'predicted_label'],
    )
    pairs, donors = directional_errors(data)
    assert pairs.empty and donors.empty
    assert pairs.columns.tolist() == PAIR_COLUMNS
    assert donors.columns.tolist() == DONOR_COLUMNS
