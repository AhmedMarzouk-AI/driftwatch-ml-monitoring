# driftwatch: serving a model and measuring when it starts to rot

A small model-serving service with drift monitoring built into the request path,
and an experiment that measures what the monitoring actually buys: how many
requests it takes to notice a change in the incoming population, and how often it
cries wolf when nothing has changed.

**Headline numbers, all measured on 1 vCPU / 2 GB:**

* A 50% case-mix shift is detected in **400 requests** (one monitoring window) by
  every detector tested, with **0 false alarms** in 10 stationary streams.
* At a 25% shift, PSI at the conventional 0.20 threshold detects only **2 of 10**
  runs; KS at 0.10 and a mean-shift z-test at 4.0 detect **10 of 10**.
* Monitoring costs **6% of throughput** (37.9 -> 35.6 requests/s) and raises
  **p99 latency from 349 ms to 664 ms**, because one request per window pays for
  the whole window's statistics.

| Detector | Threshold | 25% shift | 50% shift | 100% shift | False alarms / 1000 req |
|---|---|---|---|---|---|
| PSI | 0.10 | 10/10, 400 req | 10/10, 400 req | 10/10, 400 req | 0.011 |
| PSI | 0.20 | 2/10, 4200 req | 10/10, 400 req | 10/10, 400 req | 0.000 |
| PSI | 0.25 | 0/10 | 10/10, 400 req | 10/10, 400 req | 0.000 |
| KS | 0.10 | 10/10, 400 req | 10/10, 400 req | 10/10, 400 req | 0.011 |
| Mean shift (z) | 4.0 | 10/10, 400 req | 10/10, 400 req | 10/10, 400 req | 0.080 |

Window 400 requests, 10 repetitions per cell, 2,400 stationary requests followed
by 6,400 drifted requests. "400 req" means the first window after the change
fired, which is the fastest any window-based detector can possibly react.

## The problem

A model in production does not fail with an error. The inputs change, the score
distribution moves, and nobody notices until someone checks a dashboard that
stopped being read months ago. The usual answer is "monitor for drift". This
project asks the question the usual answer skips: how quickly, and at what cost
in false alarms?

## What this is

A service and a monitor, built to be small enough to read in one sitting:

* **`POST /predict`** takes one hospital encounter, returns a readmission
  probability and a decision at a fixed operating threshold, and appends the
  features to the current monitoring window.
* **`GET /drift`** returns the monitor's state: windows evaluated, alarms raised,
  and every detector statistic from the last window.
* **`GET /metrics`** returns Prometheus text format: request count, drift alarm
  count, windows evaluated, p50/p95 latency, and per-feature PSI.
* **`GET /health`** returns the model version and feature schema.

The model is a histogram gradient boosting classifier on the UCI diabetes
readmission data (ROC-AUC 0.669, PR-AUC 0.229, base rate 0.114). It is
deliberately ordinary: this project is about the system around a model, not about
the model.

## The experiment

`scripts/detection_experiment.py` replays real encounters as a request stream:

1. 2,400 requests from the population the model was trained on (no drift).
2. Then 6,400 requests where each one is drawn, with probability `severity`, from
   a shifted subpopulation: patients with at least one prior inpatient stay
   (33,098 of 99,343 encounters). This is a real case-mix change, not a synthetic
   perturbation of one column.
3. Each detector/threshold pair runs on the same stream, 10 repetitions with
   different seeds, and the experiment records how many requests after the onset
   the first alarm arrived, or that no alarm arrived at all.
4. A separate stationary-only pass measures false alarms per 1,000 requests.

The shift is label-free, exactly like production: the monitor never sees whether
a patient was actually readmitted.

## What the numbers mean

* **A window is a floor on reaction time.** With a 400-request window, nothing can
  be detected in fewer than 400 requests. Every detector that fires at all fires
  at 400. If you need to know sooner, the window has to shrink, and a smaller
  window raises the false-alarm rate because each statistic is noisier.
* **The conventional PSI threshold is too blunt for a moderate shift.** At 0.20,
  a 25% case-mix change was caught in 2 of 10 runs, and one detection took 4,200
  requests. Lowering the threshold to 0.10 caught all ten, at the cost of one
  false alarm in 11,000 requests. On this data the conventional threshold is not
  the right choice, and that is only knowable by measuring it.
* **KS and the mean-shift test are more sensitive here, for a reason.** The shift
  moves means and CDFs substantially (prior inpatient stays, longer stays, more
  medications), so a statistic that looks at location or shape difference sees it
  immediately. PSI is bin-based and smoother.
* **The mean-shift detector is too trigger-happy at z=4.** It alarmed on 6 of 10
  stationary streams. At 0.08 false alarms per 1,000 requests that sounds small
  until you compute what it means at 10 requests/second: an alarm roughly every
  20 minutes, which is how teams learn to ignore alerts.
* **Monitoring costs latency where it hurts.** Throughput fell 6%, but p99 went
  from 349 ms to 664 ms. The average request is unaffected; the request that
  closes a window pays for 8 features x 3 detectors of statistics inline. If p99
  matters, the window check belongs off the request path.

## Where it fails

* **Label drift is invisible here.** The monitor sees features, not outcomes. If
  the population stays identical but the relationship between features and
  readmission changes, every detector above stays silent. Catching that needs
  delayed labels and a performance tracker, which this project does not have.
* **Univariate detectors miss joint drift.** Each feature is tested alone. A shift
  in the *combination* of two features that leaves both marginals untouched would
  pass every test here.
* **The reference window is an assumption.** Everything is measured against a
  5,000-row sample of the training data. If the training data was already stale
  when the model shipped, the monitor measures drift from the wrong baseline and
  reports calm.
* **One shift type, one dataset, one model.** Case-mix change in a readmission
  model is a favourable case: the features are correlated and the subpopulation is
  genuinely different. A drift confined to one low-variance feature would be
  harder to detect, and I have not measured that.
* **Small repetition count.** 10 repetitions per cell gives a detection *rate*
  with wide error bars. The 2/10 result is robust enough to say "the 0.20
  threshold is unreliable at this severity", but not enough to put a confidence
  interval on the rate.
* **The load numbers are from a shared core.** The load test ran while a training
  job used the same vCPU, so 36-38 requests/s is not this service's ceiling. Both
  configurations ran under identical conditions, so the comparison holds; the
  absolute throughput does not generalise.

## Decisions, and how I would defend them

* **Why PSI at all.** It is the convention in credit risk and every stakeholder
  already has a rule of thumb for it ("above 0.2 is a problem"). Implementing it
  and then measuring that the rule of thumb is wrong on this data is more useful
  than picking an exotic detector nobody can interpret.
* **Why put the monitor in the request path.** Because the cost of monitoring is
  a real engineering constraint and the only honest way to measure it is to make
  the service pay it. The `DRIFTWATCH_NO_MONITOR=1` switch exists so the cost can
  be measured as a difference rather than estimated.
* **Why hysteresis.** A per-window test that alarms on any single crossing
  produces alerts nobody acts on. Requiring N consecutive windows converts the
  question into "how many windows of delay can you tolerate", which is a decision
  an operator can actually make.
* **Why replay real data instead of simulating Gaussian shifts.** A synthetic
  shift tells you how the detector behaves on a shift you invented. A real
  subpopulation tells you what happens when the referral pattern changes, which
  is the scenario the alert is supposed to catch.
* **Why the model is unremarkable.** A better model would not change any
  conclusion in the table above. Keeping it ordinary keeps the project about the
  system.
* **Why no label-based performance monitoring in this version.** It is the honest
  boundary: outcomes for a 30-day readmission arrive up to a month later, and
  building a fake instant-label loop would misrepresent how the signal arrives.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py          # UCI diabetes readmission data
python scripts/train_model.py            # ~11 s, writes artifacts/model.pkl
python scripts/detection_experiment.py --reps 10 --window 400   # ~6 min
python -m pytest tests -q                # 10 tests, ~2 s
```

Serving and load testing:

```bash
python -m uvicorn driftwatch.service:app --port 8077          # monitoring on
DRIFTWATCH_NO_MONITOR=1 python -m uvicorn driftwatch.service:app --port 8077
python scripts/loadtest.py --label monitoring_on --threads 8 --requests-per-thread 200
```

Outputs: `results/detection.json` (detection rates and latencies per detector,
threshold and severity, plus the false-alarm table), `results/loadtest.json`
(throughput and latency percentiles per configuration),
`artifacts/train_metrics.json` (model metrics).

## Layout

```
driftwatch/detectors.py   PSI (numeric and categorical), KS, mean-shift z
driftwatch/monitor.py     windowing, hysteresis, alarm bookkeeping
driftwatch/service.py     FastAPI app, Prometheus metrics, /predict /drift /health
driftwatch/features.py    the feature schema shared by training and serving
scripts/train_model.py    trains the served model, freezes the reference sample
scripts/detection_experiment.py  the detection-latency and false-alarm study
scripts/loadtest.py       concurrent HTTP load test with latency percentiles
tests/                    detector behaviour, including the smoothing regression
```

## Data licence

The diabetes readmission dataset is redistributed by UCI under its own terms;
check the UCI page. The dataset is downloaded, not vendored.
