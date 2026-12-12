import json
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from donorshift.data import load, CellData
from donorshift.nested import predict_candidates, nested_cv, run_nested
from donorshift.synthetic import make_synthetic


def test_nested_donor_isolation_and_label_independence(tmp_path):
    path = tmp_path / 'counts.csv'
    make_synthetic(4, 16, 24, seed=19).to_csv(path, index=False)
    data = load(path)
    result = run_nested(path, tmp_path / 'base', top_genes=16)
    assert result.folds.eq(4).all()
    assert result.accuracy.between(0, 1).all()
    base = json.loads((tmp_path / 'base' / 'audit.json').read_text())
    for fold in base:
        assert len(fold['inner']) == 3
        for split in fold['inner']:
            assert fold['held_out'] not in split['train'] + split['validation']
            assert set(split['train']).isdisjoint(split['validation'])
    labels = data.labels.copy()
    mask = data.donor_ids == 'D01'
    labels[mask] = np.roll(labels[mask], 1)
    changed = CellData(data.X, data.donor_ids, labels, data.cell_ids, data.gene_names)
    nested_cv(changed, tmp_path / 'changed', top_genes=16)
    new = json.loads((tmp_path / 'changed' / 'audit.json').read_text())[0]
    for key in ['chosen', 'scores', 'outer_genes', 'inner']:
        assert base[0][key] == new[key]
    a = pd.read_csv(tmp_path / 'base' / 'predictions.csv')
    b = pd.read_csv(tmp_path / 'changed' / 'predictions.csv')
    assert a.groupby(['model', 'cell_id']).size().eq(1).all()
    np.testing.assert_array_equal(a[a.donor == 'D01'].predicted_label,
                                  b[b.donor == 'D01'].predicted_label)


def test_profile_dense_sparse(tmp_path):
    path = tmp_path / 'counts.csv'
    make_synthetic(4, 16, 24, seed=19).to_csv(path, index=False)
    data = load(path)
    tr = data.donor_ids != 'D01'
    a, pa, ix = predict_candidates(data.X[tr], data.labels[tr], data.donor_ids[tr],
                                   data.X[~tr], 16, 42)
    b, pb, iy = predict_candidates(sparse.csr_matrix(data.X[tr]), data.labels[tr],
                                   data.donor_ids[tr], sparse.csr_matrix(data.X[~tr]), 16, 42)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ix, iy)
    np.testing.assert_allclose(pa['count_profile'], pb['count_profile'], atol=1e-10)


def test_nested_requires_four_donors(tmp_path):
    path = tmp_path / 'counts.csv'
    make_synthetic(3, 12, 24, seed=19).to_csv(path, index=False)
    with pytest.raises(ValueError, match='>=4 donors'):
        nested_cv(load(path), tmp_path / 'bad')
