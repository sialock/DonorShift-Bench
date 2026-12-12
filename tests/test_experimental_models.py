import numpy as np
import pytest
from scipy import sparse
from donorshift.selector import fit_selector
from donorshift.continuous_transformer import predict


def test_anova_training_only_dense_sparse():
    X = np.tile([[8., 0., 1., 1.], [0., 8., 1., 1.]], (8, 1))
    y = np.tile(['A', 'B'], 8)
    a, tr = fit_selector('anova', X, y, 2, 3)
    b, sr = fit_selector('anova', sparse.csr_matrix(X), y, 2, 3)
    np.testing.assert_array_equal(a.selected_indices_, [0, 1])
    np.testing.assert_array_equal(a.selected_indices_, b.selected_indices_)
    np.testing.assert_allclose(tr, sr.toarray())
    a.transform(np.full_like(X, 500.))
    np.testing.assert_array_equal(a.selected_indices_, [0, 1])
    with pytest.raises(ValueError, match='training labels'):
        fit_selector('anova', X, ['A'] * len(X), 2, 3)


def test_continuous_transformer_optional():
    pytest.importorskip('torch')
    X = np.tile([[0., 3., 2., 0.], [3., 0., 0., 2.]], (6, 1))
    y = np.tile(['A', 'B'], 6)
    p, c = predict(X, y, X[:4], 7, 2)
    q, d = predict(sparse.csr_matrix(X), y, sparse.csr_matrix(X[:4]), 7, 2)
    assert len(p) == 4 and set(p) <= {'A', 'B'}
    np.testing.assert_array_equal(p, q)
    np.testing.assert_allclose(c, d, atol=1e-6)
    assert np.isfinite(c).all() and ((c >= 0) & (c <= 1)).all()
