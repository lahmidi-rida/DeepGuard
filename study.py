"""Chronological refits with fixed, per-window review budgets."""
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from research import sample


def review(y, score, budget):
    if not 0 < budget <= len(y):
        raise ValueError('Invalid budget')
    selected = np.argsort(-np.asarray(score), kind='stable')[:budget]
    tp = int(y[selected].sum())
    return dict(reviewed=budget, caught=tp, missed=int(y.sum())-tp,
                precision=tp/budget, recall=tp/int(y.sum()) if y.sum() else None,
                average_precision=float(average_precision_score(y,score)) if y.sum() else None)


def evaluate(path):
    x, y, rows, _ = sample(path)
    if len(y)<100 or any(a[0]>b[0] for a,b in zip(rows,rows[1:])):
        raise ValueError('Need at least 100 ordered events')
    folds = []
    for start, end in zip(np.linspace(len(y)//2,len(y),4,dtype=int)[:-1],
                          np.linspace(len(y)//2,len(y),4,dtype=int)[1:]):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        model.fit(x[:start], y[:start])
        scores = dict(amount=x[start:end,0], history=model.predict_proba(x[start:end])[:,1])
        folds.append(dict(training=int(start), test_until=int(end),
            budgets={str(p):{m:review(y[start:end],s,max(1,len(s)*p//100))
                             for m,s in scores.items()} for p in (1,3,5)}))
    return folds


if __name__=='__main__':
    assert review(np.array([1,0,1]), [1,1,0], 1)['caught']==1
    assert review(np.array([0,0]), [1,2], 1)['recall'] is None
    folds = evaluate(sys.argv[1] if len(sys.argv)>1 else Path('sample.csv'))
    assert all(f['test_until']==g['training'] for f,g in zip(folds,folds[1:]))
    print(json.dumps(folds,indent=2))
