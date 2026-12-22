"""Paired synthetic drift scenarios with a fixed review queue per batch."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from engine import History

START, SIZE, WIDTH = 3000, 6000, 500
BUDGETS = (1, 3, 5)


def scenario(seed, shift):
    rng = np.random.default_rng(seed)
    labels = (rng.random(SIZE) < .045).astype(int)
    amounts = np.round(rng.lognormal(3.6 + labels * 1.7, 1), 2)
    accounts = rng.integers(100, size=SIZE)
    # Draw device IDs before masking to keep all other random inputs paired.
    devices = rng.integers(4, size=SIZE)
    rates = np.where(labels, .85, .08)
    if shift:
        rates[START:] = .08
    devices[rng.random(SIZE) >= rates] = 0
    history = History()
    features = [history.extract(t, u, float(a), d)
                for t, (u, a, d) in enumerate(zip(accounts, amounts, devices))]
    return np.asarray(features), labels


def score(x, y, start, stop):
    if not 2000 <= stop <= start:
        raise ValueError("Training must precede the review batch")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(x[stop-2000:stop], y[stop-2000:stop])
    return model.predict_proba(x[start:start+WIDTH])[:, 1]


def evaluate(seed, shift):
    x, y = scenario(seed, shift)
    rows = []
    for start in range(START, SIZE, WIDTH):
        truth = y[start:start+WIDTH]
        ranks = {"amount": x[start:start+WIDTH, 0],
                 "frozen": score(x, y, start, START-1000),
                 "recent": score(x, y, start, start),
                 "delayed": score(x, y, start, start-1000)}
        for method, scores in ranks.items():
            order = np.argsort(-scores, kind="stable")
            counts = np.cumsum(truth[order])
            for budget in BUDGETS:
                k = WIDTH * budget // 100
                rows.append(dict(seed=seed, shift=shift, start=start, method=method,
                                 budget=budget, reviewed=k, fraud=int(truth.sum()),
                                 caught=int(counts[k-1])))
    return rows


def experiment():
    with threadpool_limits(limits=1):
        return [r for seed in range(12) for shift in (False, True)
                for r in evaluate(seed, shift)]


if __name__ == "__main__":
    rows = experiment()
    Path(__file__).with_name("shift.json").write_text(json.dumps(rows, indent=1))
    for shift in (False, True):
        for method in ("amount", "frozen", "recent", "delayed"):
            subset = [r for r in rows if r["shift"] == shift and r["method"] == method
                      and r["budget"] == 5]
            print("shift" if shift else "stable", method,
                  sum(r["caught"] for r in subset), "/", sum(r["fraud"] for r in subset))
