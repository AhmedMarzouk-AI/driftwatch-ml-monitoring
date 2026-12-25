"""Feature schema shared by training, serving and the drift experiment.

Keeping the schema in one importable module matters for more than tidiness:
the model artifact is a pickle, and a function defined inside a script cannot be
unpickled by any other script. Anything the artifact carries must live in an
importable module.
"""

from __future__ import annotations

import pandas as pd

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
CATEGORICAL = ["age", "gender", "race", "admission_type_id", "discharge_disposition_id",
               "insulin", "A1Cresult"]


def feature_frame(row: dict) -> pd.DataFrame:
    """Build the single-row frame the pipeline expects, with the same dtypes."""
    frame = pd.DataFrame([{c: row[c] for c in NUMERIC + CATEGORICAL}])
    for c in NUMERIC:
        frame[c] = frame[c].astype(float)
    for c in CATEGORICAL:
        frame[c] = frame[c].astype(str)
    return frame
