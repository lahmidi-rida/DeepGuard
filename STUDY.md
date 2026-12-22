# Which transactions should a reviewer see first?

## Implemented

Fit standardized logistic regression on the first half of the ordered events, then refit on an expanding history before each successive test window. Compare the history features with amount alone at equal 1%, 3% and 5% review budgets. Ties keep input order.

## Run from this directory

Use Python 3.11+ with NumPy, scikit-learn and threadpoolctl.

```sh
python study.py
```

Use `python study.py sample.csv`. A replacement CSV needs time,account,amount,device,label in that order, at least 100 ordered records and both classes in the initial training window.

## Recorded findings

At 3%, each method flagged 90 of the 3,000 held-out synthetic events. The model caught 59 labeled positives versus 37 using amount alone. Ranking a completed batch assumes all scores in that batch are available. Live streaming would require a different allocation rule.

## Tested and unverified

Ten earlier tests passed. The new checks cover tied scores, zero positives and consecutive test folds. Precision, recall, missed cases and average precision are in the JSON.

Inspect [the implementation](study.py) and [the recorded output](study.json). This study is a separate command-line entry point. The original dashboard does not run it.

## Proposed only

Measure delayed labels and drift on an approved anonymized dataset. Evaluate a streaming threshold without using future scores.
