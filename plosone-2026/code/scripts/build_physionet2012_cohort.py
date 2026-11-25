"""Build the real-data cohort for Article 14 from PhysioNet/CinC Challenge 2012.

Source: https://physionet.org/content/challenge-2012/1.0.0/ (Open Access,
Open Data Commons Attribution License v1.0). 12,000 adult ICU stays (sets A, B
and C), first 48 h of each stay, outcome = in-hospital death.

Each stay becomes one row of exactly 48 features, the same width as the
synthetic cohort, so the CKKS circuit (48 input ciphertexts, 48-256-128-64-1
MLP, n = 2^15) is unchanged and latencies stay comparable. Missing values are
left as NaN; imputation, standardization and clipping happen later in
src/datagen/preprocessing.py, fitted on the training split only.

Features (48):
  admission (7): age, sex_male, height_cm, weight_admission_kg,
                 icu_csru, icu_micu, icu_sicu   (Coronary Care Unit = reference)
  48-h mean of 34 time series: albumin ... wbc (see SERIES_MEAN)
  urine_total_48h, mechvent_any
  worst values (5): gcs_min, hr_max, sbp_min (invasive or non-invasive),
                    resp_rate_max, bun_max

Cleaning (documented, applied before aggregation): -1 means missing; values
outside physiological ranges are treated as missing; pH recorded x100 and FiO2
recorded in percent are rescaled.

Inputs (already downloaded and checksum-verified):
  data/raw/physionet2012/extracted/set-{a,b,c}/*.txt
  data/raw/physionet2012/download/Outcomes-{a,b,c}.txt
Outputs:
  data/physionet2012.csv              48 features + mortality (pipeline input)
  data/physionet2012_record_ids.csv   RecordID and source set, same row order
  data/physionet2012_build.json       counts, prevalence, missingness, provenance

Run from the repository root:
    python scripts/build_physionet2012_cohort.py
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/physionet2012")
OUT_CSV = Path("data/physionet2012.csv")
OUT_IDS = Path("data/physionet2012_record_ids.csv")
OUT_INFO = Path("data/physionet2012_build.json")

SERIES_MEAN = [
    "Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine",
    "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg",
    "MAP", "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets",
    "RespRate", "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT", "WBC",
]
# The data files name troponins TroponinI/TroponinT (the project page says TropI/TropT).
COLUMN = {"TroponinI": "tropi", "TroponinT": "tropt"}

# Plausible ranges; values outside are treated as missing (recording artifacts).
RANGES = {
    "Age": (15, 120), "Height": (100, 250), "Weight": (20, 300),
    "HR": (1, 300), "RespRate": (1, 80), "Temp": (25, 45), "GCS": (3, 15),
    "SysABP": (1, 300), "DiasABP": (1, 250), "MAP": (1, 300),
    "NISysABP": (1, 300), "NIDiasABP": (1, 250), "NIMAP": (1, 300),
    "pH": (6.5, 8.0), "FiO2": (0.21, 1.0), "SaO2": (1, 100), "PaO2": (1, 800),
    "PaCO2": (1, 200),
}


def clean(parameter, values):
    v = values.astype(float)
    v[v < 0] = np.nan  # -1 = missing
    if parameter == "pH":
        v = np.where((v > 65) & (v < 800), v / 100, v)  # recorded x100
    if parameter == "FiO2":
        v = np.where(v > 1, v / 100, v)  # recorded in percent
    if parameter in RANGES:
        lo, hi = RANGES[parameter]
        v[(v < lo) | (v > hi)] = np.nan
    return v


def read_record(path):
    df = pd.read_csv(path)
    df = df[df["Parameter"].notna()]
    descriptors = df[df["Time"] == "00:00"].drop_duplicates("Parameter", keep="first")
    desc = dict(zip(descriptors["Parameter"], descriptors["Value"]))
    record_id = int(desc["RecordID"])
    series = {}
    # Time-series observations (descriptors excluded; admission weight is
    # kept separately, later Weight rows are fluid-balance measurements).
    ts = df.drop(index=descriptors.index)
    for parameter, group in ts.groupby("Parameter"):
        series[parameter] = clean(parameter, group["Value"].to_numpy())
    return record_id, desc, series


def agg(series, name, fn):
    v = series.get(name)
    if v is None:
        return np.nan
    v = v[~np.isnan(v)]
    return float(fn(v)) if len(v) else np.nan


def features(desc, series):
    row = {}
    row["age"] = clean("Age", np.array([desc.get("Age", -1)]))[0]
    gender = desc.get("Gender", -1)
    row["sex_male"] = float(gender) if gender in (0, 1) else np.nan
    row["height_cm"] = clean("Height", np.array([desc.get("Height", -1)]))[0]
    row["weight_admission_kg"] = clean("Weight", np.array([desc.get("Weight", -1)]))[0]
    icu = int(desc.get("ICUType", -1))
    row["icu_csru"] = float(icu == 2)
    row["icu_micu"] = float(icu == 3)
    row["icu_sicu"] = float(icu == 4)
    for name in SERIES_MEAN:
        row[f"{COLUMN.get(name, name.lower())}_mean"] = agg(series, name, np.mean)
    row["urine_total_48h"] = agg(series, "Urine", np.sum)
    mv = series.get("MechVent")
    row["mechvent_any"] = float(mv is not None and np.nansum(mv) > 0)
    row["gcs_min"] = agg(series, "GCS", np.min)
    row["hr_max"] = agg(series, "HR", np.max)
    sbp = [series[k] for k in ("SysABP", "NISysABP") if k in series]
    sbp = np.concatenate(sbp) if sbp else np.array([])
    sbp = sbp[~np.isnan(sbp)]
    row["sbp_min"] = float(sbp.min()) if len(sbp) else np.nan
    row["resp_rate_max"] = agg(series, "RespRate", np.max)
    row["bun_max"] = agg(series, "BUN", np.max)
    return row


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    outcomes = {}
    for s in "abc":
        with open(RAW / "download" / f"Outcomes-{s}.txt", newline="") as f:
            for r in csv.DictReader(f):
                outcomes[int(r["RecordID"])] = int(r["In-hospital_death"])

    rows, ids = [], []
    for s in "abc":
        for path in sorted((RAW / "extracted" / f"set-{s}").glob("*.txt")):
            record_id, desc, series = read_record(path)
            if record_id not in outcomes:
                raise SystemExit(f"no outcome for RecordID {record_id}")
            row = features(desc, series)
            row["mortality"] = outcomes[record_id]
            rows.append(row)
            ids.append({"RecordID": record_id, "set": s})

    df = pd.DataFrame(rows)
    n_features = df.shape[1] - 1
    if n_features != 48:
        raise SystemExit(f"expected 48 features, built {n_features}")
    if df["mortality"].isna().any():
        raise SystemExit("missing outcome labels")

    df.to_csv(OUT_CSV, index=False)
    pd.DataFrame(ids).to_csv(OUT_IDS, index=False)
    feature_cols = [c for c in df.columns if c != "mortality"]
    info = {
        "source": "https://physionet.org/content/challenge-2012/1.0.0/",
        "license": "Open Data Commons Attribution License v1.0",
        "n_stays": int(len(df)),
        "n_features": n_features,
        "prevalence": float(df["mortality"].mean()),
        "deaths": int(df["mortality"].sum()),
        "missing_rate": {c: round(float(df[c].isna().mean()), 4) for c in feature_cols},
        "output_sha256": sha256(OUT_CSV),
    }
    OUT_INFO.write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "missing_rate"}, indent=2))
    worst = sorted(info["missing_rate"].items(), key=lambda kv: -kv[1])[:12]
    print("most missing:", worst)


if __name__ == "__main__":
    main()
