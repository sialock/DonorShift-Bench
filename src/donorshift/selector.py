"""Optional supervised, training-only ANOVA feature selection."""
import numpy as np
from scipy import sparse
from sklearn.feature_selection import f_classif
from .preprocess import TrainOnlyHVG, normalize_log1p


class TrainOnlyANOVA(TrainOnlyHVG):
    """Rank eligible genes by training-class ANOVA F statistics."""

    def fit(self, X_train, y_train):
        if len(y_train) != X_train.shape[0] or len(set(y_train)) < 2:
            raise ValueError('ANOVA requires aligned training labels and >=2 classes')
        if sparse.issparse(X_train):
            X_train = X_train.tocsr(copy=True)
            X_train.eliminate_zeros()
            detections = np.asarray(X_train.getnnz(axis=0)).ravel()
        else:
            detections = np.count_nonzero(X_train, axis=0)
        eligible = np.flatnonzero(detections >= self.min_cells)
        if eligible.size < 2:
            raise ValueError('Fewer than two genes pass training-only min_cells filter')
        with np.errstate(divide='ignore', invalid='ignore'):
            scores = np.nan_to_num(f_classif(normalize_log1p(X_train)[:, eligible], y_train)[0],
                                   nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        order = np.lexsort((eligible, -scores))
        self.selected_indices_ = np.sort(eligible[order[:self.n_top]])
        return self

    def fit_transform(self, X_train, y_train):
        return self.fit(X_train, y_train).transform(X_train)


def fit_selector(method, X_train, y_train, top_genes, min_cells):
    """Return fitted selector and training matrix, without test inputs."""
    if method == 'hvg':
        selector = TrainOnlyHVG(top_genes, min_cells)
        transformed = selector.fit_transform(X_train)
    elif method == 'anova':
        selector = TrainOnlyANOVA(top_genes, min_cells)
        transformed = selector.fit_transform(X_train, y_train)
    else:
        raise ValueError('feature_selection must be hvg or anova')
    return selector, transformed
