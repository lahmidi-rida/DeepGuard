# DeepGuard

What happens when a fraud detector loses its strongest signal? DeepGuard compares four classifiers, explains individual decisions and tests whether retraining improves a limited review queue.

## Device shift experiment

Open **sample-report/index.html** offline and select **Drift experiment**. Switch between Stable and Device shift, then change the review budget. The model selector and cutoff on Overview belong to a separate experiment.

| Method | Stable frauds caught | After device shift | Recall after shift |
|---|---:|---:|---:|
| Amount alone | 704 | 704 | 43.4% |
| Frozen logistic regression | 997 | 533 | 32.9% |
| Rolling logistic regression | 1,000 | 646 | 39.8% |
| Rolling with delayed labels | 999 | 590 | 36.4% |

At a 5% budget each method reviews 1,800 of 36,000 events in each scenario. Each scenario contains the same 1,622 frauds. After the shift, immediate refitting caught 113 more frauds than the frozen model. Ranking by amount alone caught another 58. This reversal is specific to a simulation where spending remains informative after the device signal disappears.

### Reproduce the comparison

Run `python shift.py` and then `python research.py` with the dependencies below. [Simulation code](shift.py) and [per-batch results](shift.json) cover 12 seeds, two scenarios, six batches, four policies and three budgets. Run `python -m unittest -v` for the regression tests.

- Each seed generates paired 6,000-event streams with identical accounts, amounts, times and labels. For frauds after the first 3,000 events, the probability of drawing a random device instead of using device zero falls from 85% to 8%, matching ordinary events. A random draw can itself be zero.
- The frozen model uses events 0 through 1,999. At each batch start, rolling models fit a scaler and classifier on the last 2,000 available labels. The delayed variant excludes the most recent 1,000 events. Features can use prior unlabeled activity.
- Each queue ranks a whole batch of 500 transactions, breaking ties by arrival order. Analysts review the top 5, 15 or 25. This assumes batch review and eventual labels for every event. The simulation does not measure live payment decisions, review time or the impact of only observing labels for reviewed cases.
- The heatmap pools fraud counts over streams. The paired comparison counts wins per seed. The two scenarios share labels and should not be treated as independent samples.

[Earlier budget study](STUDY.md) compares amount and history on the original sample.

![DeepGuard held-out decisions and model comparison](comparison.svg)

## Open the demo

Download and extract the repository. Open **sample-report/index.html** in a browser. It works offline without Python or external scripts.

1. **Overview** — Move the threshold up and watch how false alarms and missed fraud change. Restore the validation cutoff before reporting results.
2. **Review queue** — Inspect flagged cases or missed fraud. Choose **With explanation** and click **SHAP** to see signed contributions. The JSON export includes every matching record.
3. **Model comparison** — Compare four validation-selected cutoffs. These metrics stay fixed when you move the exploratory slider.
4. **Event monitor** — Play the held-out events in chronological order. To score new fictional events as they arrive, start the separate local server below.

## Results on the synthetic sample

The original sample contains 6,000 simulated events. The first 3,600 train the models, the next 1,200 set the cutoffs and select the default model, and the last 1,200 measure performance. The test set contains 49 fraud cases.

| Model | Cutoff | Precision | Recall | F1 | Average precision | Test cost |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.13 | 43.7% | 77.6% | 0.559 | 0.696 | 137 |
| Random forest | 0.15 | 41.6% | 75.5% | 0.536 | 0.646 | 148 |
| Gradient boosting | 0.06 | 31.1% | 77.6% | 0.444 | 0.598 | 172 |
| Neural network | 0.08 | 33.3% | 77.6% | 0.463 | 0.696 | 164 |

[Machine-readable metrics](sample-report/metrics.json) · [Evaluation code](research.py) · [Synthetic data](sample.csv)

Logistic regression minimized **validation cost** at 121 units. The test set yielded 38 true positives, 49 false positives, 11 false negatives and 1,102 true negatives. Reviewing 87 events caught 38 frauds. The neural network had slightly higher average precision before rounding but produced 27 more false alarms at the same recall. This illustrates the distinction between ranking performance and a review policy.

The default policy charges 8 units per missed fraud and 1 per false alarm. These are illustrative weights. A policy allowing every transaction would cost 392 units on this sample. Cutoffs range from 0.01 to 0.99 in steps of 0.01 with ties resolved toward the lower cutoff. Exploring the test slider is a demonstration. Use a new holdout for subsequent model selection.

## Reproduce or run live

Use Python 3.12 in a virtual environment. On Windows, **Start-DeepGuard.cmd** creates the environment and starts the local monitor. For manual setup from this folder, run

```sh
python -m pip install -r requirements.txt
python research.py
python -m unittest -v
python monitor.py
```

Visit [the local monitor](http://127.0.0.1:8788), choose Event monitor and submit fictional events. The monitor uses the original random forest trained on the training split, with its own validation cutoff. New events use a fresh, in-memory history. Only the last 20 events are shown. Restarting clears the state. This is a local single-user demonstration. No payment systems are connected.

For an API demonstration in PowerShell, keep the server running and execute

```powershell
$body = @{account="demo"; amount=180; device=1} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8788/score -ContentType application/json -Body $body
```

## Real-data experiment

The included results use synthetic records only. A separate adapter supports [OpenML creditcard, dataset 1597](https://www.openml.org/d/1597). Review the dataset terms and citation before use. Install the research dependencies and choose one source.

```sh
python -m pip install -r requirements-research.txt
python research.py --openml
# Alternatively, use a local ULB-format CSV
python research.py --creditcard data/creditcard.csv
```

Append `--xgboost` to either command to add a fifth estimator. The real-data path sorts by Time and uses V1 through V28 plus Amount. Class supplies the label. This schema lacks account and device identifiers, so account features and the six-feature SHAP panel are disabled. Real-data results belong in a separate comparison. The full dataset requires more memory and time than the demo. The OpenML download and optional XGBoost run have not been verified in this release.

For a custom chronologically ordered event CSV with the same header as sample.csv, run `python research.py --events data/events.csv`. Timestamps use seconds. Device 0 denotes the primary device. Amounts must be positive and each split must include both labels. Custom runs overwrite private-report/. The report embeds held-out records. Never commit personal records or share private exports.

## Design and evaluation

```mermaid
flowchart TD
  A[Ordered events] --> B[Prior account history]
  B --> C[Training features]
  C --> D[Four classifiers]
  D --> E[Validation cost and cutoff]
  E --> F[Held-out predictions]
  F --> G[Review queue]
  F --> H[Confusion matrix]
  D --> I[Feature attributions]
  I --> G
```

The original engine.py supplies account history and the baseline random forest experiment. Run `python dashboard.py` to rebuild the original report.html. The new research.py keeps label-free history across split boundaries, computes features before inserting each event, and fits scaling only on training rows. It uses log amount, amount relative to recent spending, recent count, device novelty, time since the previous event and secondary-device status. The rolling window is ten minutes. Previously seen devices are tracked across the full history.

For each model's 12 highest test scores, the explainer evaluates all 64 subsets of six features. It fills absent features from the same 32 seeded training rows and averages model scores to define the reference game. Exact Shapley weights yield contributions that sum with the reference score to the prediction. This is an interventional SHAP calculation for a finite background. Correlated features can create unrealistic combinations. Contributions describe the model, not causes of fraud.

The synthetic generator links labels to spending and device behavior by construction. The scores are uncalibrated, and one temporal split cannot establish generalization. Future work includes calibration and evaluation with independently collected data. The GitHub workflow runs unit tests and browser interactions and captures screenshots as an artifact.

Dataset attribution for the optional experiment: Dal Pozzolo, Caelen, Johnson and Bontempi (2015), *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI.

## Investigation workflow

Select a review case, enter a disposition and save a note. History lives in the current page and resets on reload. With monitor.py running, open Event monitor and run `python stream_demo.py` in a second terminal. The last 50 of 100 synthetic inputs have fivefold amounts. After 50 events the panel computes population stability index over ten score bins, adding 0.5 to each count. The comparison uses up to 200 recent scores against validation. Different timing and previously unseen accounts also affect these scores. Distribution shift does not prove that model accuracy declined.
