from collections import deque, defaultdict
import random, math, sys, csv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def stream(n=6000):
    rng = random.Random(8)
    for t in range(n):
        user = rng.randrange(100)
        fraud = rng.random() < 0.045
        amount = round(rng.lognormvariate(5.3 if fraud else 3.6, 1), 2)
        device = rng.randrange(4) if rng.random() < (0.85 if fraud else 0.08) else 0
        yield t, user, amount, device, int(fraud)


class History:
    def __init__(self):
        self.windows = defaultdict(deque)
        self.devices = defaultdict(set)
        self.last = -1

    def extract(self, t, user, amount, device):
        if t < self.last or amount <= 0 or not math.isfinite(amount):
            raise ValueError("ordered timestamps and positive amounts required")
        self.last = t
        q = self.windows[user]
        while q and q[0][0] <= t - 600:
            q.popleft()
        avg = sum(a for _, a in q) / len(q) if q else 50
        x = [
            math.log1p(amount),
            amount / avg,
            len(q),
            int(device not in self.devices[user]),
            t - q[-1][0] if q else 600,
            int(device != 0),
        ]
        q.append((t, amount))
        self.devices[user].add(device)
        return x


def analyze(events):
    h = History()
    X = [h.extract(*e[:4]) for e in events]
    y = [e[-1] for e in events]
    a, b = int(len(y) * 0.6), int(len(y) * 0.8)
    if any(set(z) != {0, 1} for z in [y[:a], y[a:b], y[b:]]):
        raise ValueError("Each chronological split needs both classes")
    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=4, random_state=8
    ).fit(X[:a], y[:a])
    prob = model.predict_proba(X[a:])[:, 1]

    def loss(cut):
        return sum(
            (8 if label else 1) for p, label in zip(prob, y[a:b]) if (p >= cut) != label
        )

    cut = min([i / 100 for i in range(1, 100)], key=loss)
    test = prob[b - a :]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y[b:], test >= cut, average="binary", zero_division=0
    )
    rows = []
    for event, x, p in zip(events[b:], X[b:], test):
        tags = [
            label
            for flag, label in zip(
                [x[1] > 3, x[3], x[2] >= 9, x[5]],
                ["amount spike", "new device", "velocity", "secondary device"],
            )
            if flag
        ]
        rows.append(
            [
                *event[:3],
                round(float(p), 4),
                "review" if p >= cut else "allow",
                ", ".join(tags) or "—",
                event[-1],
            ]
        )
    return (
        {
            "Precision": f"{precision:.1%}",
            "Recall": f"{recall:.1%}",
            "F1": round(float(f1), 3),
            "Threshold": cut,
            "Avg precision": round(float(average_precision_score(y[b:], test)), 3),
        },
        {"Risk by time": test.tolist(), "Cutoff": [cut] * len(test)},
        ["Time", "Account", "Amount", "Score", "Decision", "Signals", "Truth"],
        sorted(rows, key=lambda r: -r[3]),
    )


def demo():
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            return analyze(
                [
                    (int(t), u, float(a), int(d), int(y))
                    for t, u, a, d, y in list(csv.reader(f))[1:]
                ]
            )
    return analyze(list(stream()))
