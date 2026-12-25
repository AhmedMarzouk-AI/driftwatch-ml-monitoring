"""Train the model the service serves, and freeze the reference distribution.

The model is deliberately the same kind used in the tabular project (histogram
gradient boosting on a small, readable feature set) so that this project stays
about the system, not about chasing a better score.

Outputs artifacts/model.pkl with:
  model               fitted sklearn Pipeline
  threshold           operating threshold chosen on a held-out split
  reference           per-feature reference values (numeric arrays, categorical counts)
  numeric_features    list
  categorical_features list
  feature_frame       function turning a dict into a one-row DataFrame
  version             a string identifying this artifact
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from driftwatch.features import CATEGORICAL, NUMERIC, feature_frame  # noqa: E402
DEATH_OR_HOSPICE = [11, 13, 14, 19, 20, 21]
REFERENCE_ROWS = 5000


def main() -> None:
    data = ROOT / "data" / "diabetic_data.csv"
    df = pd.read_csv(data, na_values="?", low_memory=False)
    df = df[~df["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)].copy()
    df["target"] = (df["readmitted"] == "<30").astype(int)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)

    X = df[NUMERIC + CATEGORICAL]
    y = df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0,
                                              stratify=y)
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL),
    ])
    model = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
        early_stopping=False, random_state=0))])
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    metrics = {"roc_auc": float(roc_auc_score(y_te, proba)),
               "pr_auc": float(average_precision_score(y_te, proba)),
               "base_rate": float(y_te.mean())}

    # Operating threshold: the point that maximises F1 on the held-out split.
    # In a real deployment this comes from the cost of a missed readmission, but
    # the service only needs one defensible number to expose.
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.02, 0.6, 60):
        pred = proba >= t
        tp = int(((pred == 1) & (y_te == 1)).sum())
        fp = int(((pred == 1) & (y_te == 0)).sum())
        fn = int(((pred == 0) & (y_te == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    metrics["threshold"] = best_t
    metrics["f1_at_threshold"] = best_f1

    # Reference distribution: a random slice of the training rows. This is what
    # the monitor compares incoming windows against.
    ref_sample = X_tr.sample(n=REFERENCE_ROWS, random_state=0)
    reference = {c: ref_sample[c].to_numpy(dtype=float) for c in NUMERIC}
    for c in CATEGORICAL:
        reference[c] = {str(k): int(v) for k, v in ref_sample[c].value_counts().items()}

    version = hashlib.sha1(
        (json.dumps(metrics, sort_keys=True) + str(len(X_tr))).encode()).hexdigest()[:10]
    artifact = {"model": model, "threshold": best_t, "reference": reference,
                "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
                "feature_frame": feature_frame, "version": version, "metrics": metrics}

    out = ROOT / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as fh:
        pickle.dump(artifact, fh)
    with open(out / "train_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"trained on {len(X_tr):,} rows, held out {len(X_te):,}")
    print(f"ROC-AUC {metrics['roc_auc']:.4f}  PR-AUC {metrics['pr_auc']:.4f}  "
          f"base {metrics['base_rate']:.4f}")
    print(f"threshold {best_t:.3f}  F1 {best_f1:.4f}  version {version}")
    print(f"wrote {out / 'model.pkl'}")


if __name__ == "__main__":
    main()
