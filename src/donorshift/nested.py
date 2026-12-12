"""Experimental nested donor CV with ANOVA, count profiles and RF."""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupKFold

from . import __version__
from .data import load
from .preprocess import normalize_log1p
from .utils import sha256_file

MODELS = ('RF', 'count_profile', 'ensemble')


def predict_candidates(x, y, donors, z, k=48, seed=42):
    """Fit candidates on training counts only; scores are not calibrated."""
    if sparse.issparse(x):
        x = x.tocsr(copy=True)
        x.eliminate_zeros()
        detections = np.asarray(x.getnnz(axis=0)).ravel()
    else:
        detections = np.count_nonzero(x, axis=0)
    eligible = np.flatnonzero(detections >= 3)
    if len(eligible) < 2 or len(set(y)) < 2 or k < 2:
        raise ValueError('Need >=2 eligible genes, >=2 training classes and top_genes>=2')
    a, b = normalize_log1p(x), normalize_log1p(z)
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = np.nan_to_num(f_classif(a[:, eligible], y)[0],
                               nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    ix = np.sort(eligible[np.lexsort((eligible, -scores))[:k]])
    rf = RandomForestClassifier(n_estimators=80, max_features='sqrt',
                                class_weight='balanced_subsample', n_jobs=1,
                                random_state=seed)
    rf.fit(a[:, ix], y)
    p = rf.predict_proba(b[:, ix])
    classes = rf.classes_

    def proportions(m):
        raw = m[:, ix]
        raw = (raw.toarray() if sparse.issparse(raw) else raw).astype(float)
        total = raw.sum(axis=1, keepdims=True)
        return np.divide(raw, total, out=np.zeros_like(raw), where=total > 0)

    raw = proportions(x)
    profiles = []
    for c in classes:
        q = [raw[(y == c) & (donors == d)].mean(0) for d in np.unique(donors[y == c])]
        q = [v / v.sum() for v in q if v.sum() > 0]
        profiles.append(np.mean(q, axis=0) if q else np.ones(len(ix)) / len(ix))
    # Fixed shrinkage and effective-count scale from the synthetic experiment.
    pc = softmax(20 * proportions(z) @ np.log(.9 * np.asarray(profiles) + .1 / len(ix)).T,
                 axis=1)
    return classes, dict(RF=p, count_profile=pc, ensemble=.5 * (p + pc)), ix


def _metrics(y, pred):
    return (accuracy_score(y, pred),
            f1_score(y, pred, labels=np.unique(y), average='macro', zero_division=0),
            matthews_corrcoef(y, pred))


def nested_cv(data, out, top_genes=48, seed=42):
    """Outer LODO; candidate selection using three grouped inner splits only."""
    X, y, d = data.X, data.labels, data.donor_ids
    if sparse.issparse(X):
        X = X.tocsr()
    if len(np.unique(d)) < 4 or top_genes < 2:
        raise ValueError('Need >=4 donors and >=2 selected genes')
    rows, preds, audit = [], [], []
    for f, hold in enumerate(np.unique(d)):
        tr, te = np.flatnonzero(d != hold), np.flatnonzero(d == hold)
        dt, yt = d[tr], y[tr]
        base = seed + 1009 * f + 7919
        inner = {m: [] for m in MODELS}
        splits = []
        for i, (a, b) in enumerate(GroupKFold(n_splits=3).split(X[tr], yt, dt)):
            if set(dt[a]) & set(dt[b]) or hold in dt[a] or hold in dt[b]:
                raise RuntimeError('Donor overlap in nested validation')
            c, p, ix = predict_candidates(X[tr[a]], yt[a], dt[a], X[tr[b]],
                                          top_genes, base + 31 * (i + 1))
            for m, v in p.items():
                pred = c[v.argmax(1)]
                for donor in np.unique(dt[b]):
                    mask = dt[b] == donor
                    inner[m].append(_metrics(yt[b][mask], pred[mask]))
            splits.append(dict(train=sorted(set(dt[a])), validation=sorted(set(dt[b])),
                               genes=data.gene_names[ix].tolist()))
        scores = {m: np.mean(v, axis=0).tolist() for m, v in inner.items()}
        chosen = max(MODELS, key=lambda m: (scores[m][0], scores[m][1], -MODELS.index(m)))
        c, p, ix = predict_candidates(X[tr], yt, dt, X[te], top_genes, base)
        audit.append(dict(held_out=hold, inner=splits, scores=scores, chosen=chosen,
                          outer_genes=data.gene_names[ix].tolist(),
                          unseen_labels=sorted(set(y[te]) - set(yt))))
        for m in (*MODELS, 'nested_selected'):
            actual = chosen if m == 'nested_selected' else m
            pred = c[p[actual].argmax(1)]
            acc, f1, mcc = _metrics(y[te], pred)
            rows.append(dict(donor=hold, model=m, chosen=actual, accuracy=acc,
                             macro_f1=f1, mcc=mcc, n_test=len(te)))
            preds.extend(dict(donor=hold, model=m, cell_id=cid, true_label=a,
                              predicted_label=b)
                         for cid, a, b in zip(data.cell_ids[te], y[te], pred))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(preds).to_csv(out / 'predictions.csv', index=False)
    (out / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return result


def run_nested(input_path, output_dir, top_genes=48, seed=42,
               donor_col='donor_id', label_col='cell_type', counts_layer=None):
    """Load raw counts, run the experimental benchmark, and record provenance."""
    data = load(input_path, donor_col, label_col, counts_layer)
    result = nested_cv(data, output_dir, top_genes, seed)
    out = Path(output_dir)
    summary = result.groupby('model').agg(
        accuracy=('accuracy', 'mean'), macro_f1=('macro_f1', 'mean'),
        mcc=('mcc', 'mean'), worst_donor=('accuracy', 'min'), folds=('donor', 'size'))
    summary.to_csv(out / 'summary.csv')
    config = dict(input=Path(input_path).name, sha256=sha256_file(input_path),
                  top_genes=top_genes, seed=seed, min_cells=3,
                  donor_col=donor_col, label_col=label_col, counts_layer=counts_layer,
                  python=platform.python_version(), donorshift=__version__,
                  sklearn=sklearn.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, pandas=pd.__version__,
                  status='experimental', outer='LODO', inner='3-fold GroupKFold',
                  candidates=list(MODELS), selection='mean donor accuracy, then macro F1',
                  note='Synthetic validation only; candidate scores are uncalibrated.')
    (out / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    return summary
