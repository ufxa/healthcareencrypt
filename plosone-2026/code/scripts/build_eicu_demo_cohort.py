"""Build an external-validation cohort from the eICU Collaborative Research Database Demo.

Source: https://physionet.org/content/eicu-crd-demo/2.0.1/ (Open Access, Open Data
Commons Open Database License v1.0). Multi-centre US ICU data (Philips eICU programme).

Goal: the SAME 48 features, in the same order and units, as data/processed/
physionet2012.csv (scripts/build_physionet2012_cohort.py), so the networks trained
on PhysioNet 2012 can be applied unchanged (external validation, no re-training).

Inclusion (mirrors the PhysioNet/CinC 2012 challenge): adults (age >= 16), first ICU
stay of the hospitalization (unitvisitnumber == 1), ICU stay >= 48 h, known hospital
discharge status. Sensitivity cohort (--min-hours 24): stays >= 24 h, features from
the available part of the first 48 h.
Window: unit admission (offset 0) to 48 h (offset 2880 min). Outcome: in-hospital
death (hospitaldischargestatus == "Expired").

Mapping (documented, not exact equivalence):
  vitals: vitalPeriodic (HR, respiration, temperature, invasive systemic BP) plus the
          same items charted in nurseCharting; non-invasive BP from vitalAperiodic plus
          nurseCharting; GCS = nurseCharting "GCS Total".
  SaO2 = lab "O2 Sat (%)" (arterial saturation, as in PhysioNet 2012, not pulse SpO2).
  labs: lab table names (see LAB); FiO2 recorded in percent is rescaled.
  urine_total_48h = sum of intakeOutput rows whose cellpath contains "Urine".
  mechvent_any = APACHE day-1 ventilation or intubation (apachePredVar.ventday1,
          apacheApsVar.intubated/vent).
  ICU type -> PhysioNet categories: Cardiac ICU, CCU-CTICU -> CCU (reference);
          CSICU, CTICU -> CSRU; MICU -> MICU; SICU -> SICU; Med-Surg ICU and Neuro
          ICU -> SICU if admitted from operating/recovery room/PACU, else MICU.
  age "> 89" -> 90.
Also stored per stay (not a feature): hospitalid, original unittype and APACHE IVa
predicted hospital mortality (comparator), when available.

Outputs:
  data/processed/eicu_demo{_suffix}.csv        48 features + mortality
  data/processed/eicu_demo{_suffix}_meta.csv   ids, hospital, unittype, APACHE IVa
  data/processed/eicu_demo{_suffix}_build.json counts, prevalence, missingness, sha256

    python3 scripts/build_eicu_demo_cohort.py [--min-hours 48]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_physionet2012_cohort import RANGES, clean  # noqa: E402  (same cleaning rules)

RAW = Path("data/raw/eicu_demo")
REFERENCE = Path("data/processed/physionet2012.csv")
WINDOW = 48 * 60

LAB = {
    "Albumin": ["albumin"], "ALP": ["alkaline phos."], "ALT": ["ALT (SGPT)"],
    "AST": ["AST (SGOT)"], "Bilirubin": ["total bilirubin"], "BUN": ["BUN"],
    "Cholesterol": ["total cholesterol"], "Creatinine": ["creatinine"], "FiO2": ["FiO2"],
    "Glucose": ["glucose"], "HCO3": ["bicarbonate", "HCO3"], "HCT": ["Hct"],
    "K": ["potassium"], "Lactate": ["lactate"], "Mg": ["magnesium"], "Na": ["sodium"],
    "PaCO2": ["paCO2"], "PaO2": ["paO2"], "pH": ["pH"], "Platelets": ["platelets x 1000"],
    "SaO2": ["O2 Sat (%)"], "TroponinI": ["troponin - I"], "TroponinT": ["troponin - T"],
    "WBC": ["WBC x 1000"],
}
NURSE = {
    "HR": [("Heart Rate", "Heart Rate")],
    "RespRate": [("Respiratory Rate", "Respiratory Rate")],
    "Temp": [("Temperature", "Temperature (C)")],
    "NISysABP": [("Non-Invasive BP", "Non-Invasive BP Systolic")],
    "NIDiasABP": [("Non-Invasive BP", "Non-Invasive BP Diastolic")],
    "NIMAP": [("Non-Invasive BP", "Non-Invasive BP Mean")],
    "SysABP": [("Invasive BP", "Invasive BP Systolic")],
    "DiasABP": [("Invasive BP", "Invasive BP Diastolic")],
    "MAP": [("Invasive BP", "Invasive BP Mean")],
    "GCS": [("Glasgow coma score", "GCS Total")],
}
VITAL_PERIODIC = {"HR": "heartrate", "RespRate": "respiration", "Temp": "temperature",
                  "SysABP": "systemicsystolic", "DiasABP": "systemicdiastolic",
                  "MAP": "systemicmean"}
VITAL_APERIODIC = {"NISysABP": "noninvasivesystolic", "NIDiasABP": "noninvasivediastolic",
                   "NIMAP": "noninvasivemean"}
SURGICAL_SOURCES = {"Operating Room", "Recovery Room", "PACU"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def in_window(df, offset_col, ids):
    return df[df["patientunitstayid"].isin(ids) & df[offset_col].between(0, WINDOW)]


def icu_dummies(row):
    t = row["unittype"]
    if t in ("CSICU", "CTICU"):
        cat = "csru"
    elif t == "MICU":
        cat = "micu"
    elif t == "SICU":
        cat = "sicu"
    elif t in ("Med-Surg ICU", "Neuro ICU"):
        cat = "sicu" if row["unitadmitsource"] in SURGICAL_SOURCES else "micu"
    else:  # Cardiac ICU, CCU-CTICU
        cat = "ccu"
    return {"icu_csru": float(cat == "csru"), "icu_micu": float(cat == "micu"),
            "icu_sicu": float(cat == "sicu")}, cat


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-hours", type=int, default=48)
    args = parser.parse_args()
    suffix = "" if args.min_hours == 48 else f"_min{args.min_hours}h"

    p = pd.read_csv(RAW / "patient.csv.gz")
    age = pd.to_numeric(p["age"].replace("> 89", "90"), errors="coerce")
    keep = ((age >= 16) & (p["unitvisitnumber"] == 1)
            & (p["unitdischargeoffset"] >= args.min_hours * 60)
            & p["hospitaldischargestatus"].isin(["Alive", "Expired"]))
    cohort = p[keep].copy()
    cohort["age_num"] = age[keep]
    ids = set(cohort["patientunitstayid"])
    series = {sid: {} for sid in ids}

    def add(sid, name, values):
        v = clean(name, np.asarray(values, dtype=float))
        series[sid].setdefault(name, []).append(v)

    lab = in_window(pd.read_csv(RAW / "lab.csv.gz"), "labresultoffset", ids)
    for name, labnames in LAB.items():
        sub = lab[lab["labname"].isin(labnames)]
        for sid, g in sub.groupby("patientunitstayid"):
            v = pd.to_numeric(g["labresult"], errors="coerce").to_numpy()
            if name == "FiO2":
                v = np.where(v > 1, v / 100, v)
            add(sid, name, v)

    nurse = in_window(pd.read_csv(RAW / "nurseCharting.csv.gz"), "nursingchartoffset", ids)
    for name, pairs in NURSE.items():
        for label, valname in pairs:
            sub = nurse[(nurse["nursingchartcelltypevallabel"] == label)
                        & (nurse["nursingchartcelltypevalname"] == valname)]
            for sid, g in sub.groupby("patientunitstayid"):
                add(sid, name, pd.to_numeric(g["nursingchartvalue"], errors="coerce").to_numpy())

    vp = in_window(pd.read_csv(RAW / "vitalPeriodic.csv.gz"), "observationoffset", ids)
    for name, col in VITAL_PERIODIC.items():
        for sid, g in vp[["patientunitstayid", col]].dropna().groupby("patientunitstayid"):
            add(sid, name, g[col].to_numpy())
    va = in_window(pd.read_csv(RAW / "vitalAperiodic.csv.gz"), "observationoffset", ids)
    for name, col in VITAL_APERIODIC.items():
        for sid, g in va[["patientunitstayid", col]].dropna().groupby("patientunitstayid"):
            add(sid, name, g[col].to_numpy())

    io = in_window(pd.read_csv(RAW / "intakeOutput.csv.gz"), "intakeoutputoffset", ids)
    urine = io[io["cellpath"].str.contains("Urine", case=False, na=False)]
    urine_sum = urine.groupby("patientunitstayid")["cellvaluenumeric"].sum()

    pv = pd.read_csv(RAW / "apachePredVar.csv.gz").set_index("patientunitstayid")
    av = pd.read_csv(RAW / "apacheApsVar.csv.gz").set_index("patientunitstayid")
    vent_ids = set(pv.index[pv["ventday1"] == 1]) | set(av.index[(av["intubated"] == 1) | (av["vent"] == 1)])
    apache = pd.read_csv(RAW / "apachePatientResult.csv.gz")
    apache = apache[(apache["apacheversion"] == "IVa") & (apache["predictedhospitalmortality"] >= 0)]
    apache = apache.set_index("patientunitstayid")["predictedhospitalmortality"]

    reference_cols = pd.read_csv(REFERENCE, nrows=1).columns.tolist()
    rows, meta = [], []
    for _, r in cohort.sort_values("patientunitstayid").iterrows():
        sid = r["patientunitstayid"]
        s = {k: np.concatenate(v) for k, v in series[sid].items()}
        s = {k: v[~np.isnan(v)] for k, v in s.items()}

        def agg(name, fn):
            v = s.get(name)
            return float(fn(v)) if v is not None and len(v) else np.nan

        row = {"age": clean("Age", np.array([r["age_num"]]))[0],
               "sex_male": 1.0 if r["gender"] == "Male" else 0.0 if r["gender"] == "Female" else np.nan,
               "height_cm": clean("Height", np.array([r["admissionheight"]], dtype=float))[0],
               "weight_admission_kg": clean("Weight", np.array([r["admissionweight"]], dtype=float))[0]}
        dummies, cat = icu_dummies(r)
        row.update(dummies)
        for name in ["Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol",
                     "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K",
                     "Lactate", "Mg", "MAP", "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2",
                     "PaO2", "pH", "Platelets", "RespRate", "SaO2", "SysABP", "Temp",
                     "TroponinI", "TroponinT", "WBC"]:
            col = {"TroponinI": "tropi", "TroponinT": "tropt"}.get(name, name.lower())
            row[f"{col}_mean"] = agg(name, np.mean)
        row["urine_total_48h"] = float(urine_sum.get(sid, np.nan))
        row["mechvent_any"] = float(sid in vent_ids)
        row["gcs_min"] = agg("GCS", np.min)
        row["hr_max"] = agg("HR", np.max)
        sbp = np.concatenate([s.get("SysABP", np.array([])), s.get("NISysABP", np.array([]))])
        row["sbp_min"] = float(sbp.min()) if len(sbp) else np.nan
        row["resp_rate_max"] = agg("RespRate", np.max)
        row["bun_max"] = agg("BUN", np.max)
        row["mortality"] = int(r["hospitaldischargestatus"] == "Expired")
        rows.append(row)
        meta.append({"patientunitstayid": int(sid), "hospitalid": int(r["hospitalid"]),
                     "unittype": r["unittype"], "icu_category": cat,
                     "unit_los_h": float(r["unitdischargeoffset"]) / 60,
                     "apache_iva_pred_hosp_mortality": float(apache.get(sid, np.nan))})

    df = pd.DataFrame(rows)
    missing_cols = [c for c in reference_cols if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"columns not built: {missing_cols}")
    df = df[reference_cols]
    out_csv = Path(f"data/processed/eicu_demo{suffix}.csv")
    df.to_csv(out_csv, index=False, lineterminator="\n")
    pd.DataFrame(meta).to_csv(f"data/processed/eicu_demo{suffix}_meta.csv", index=False,
                              lineterminator="\n")
    feats = [c for c in reference_cols if c != "mortality"]
    info = {
        "source": "https://physionet.org/content/eicu-crd-demo/2.0.1/",
        "license": "Open Data Commons Open Database License v1.0",
        "raw_sha256": {f.name: sha256(f) for f in sorted(RAW.glob("*.csv.gz"))},
        "inclusion": {"age_min": 16, "first_unit_stay": True, "min_unit_hours": args.min_hours,
                      "known_discharge_status": True},
        "n_stays_demo": int(len(p)), "n_stays": int(len(df)),
        "n_hospitals": int(pd.DataFrame(meta)["hospitalid"].nunique()),
        "deaths": int(df["mortality"].sum()), "prevalence": float(df["mortality"].mean()),
        "icu_category_counts": pd.DataFrame(meta)["icu_category"].value_counts().to_dict(),
        "apache_iva_available": int(pd.DataFrame(meta)["apache_iva_pred_hosp_mortality"].notna().sum()),
        "missing_rate": {c: round(float(df[c].isna().mean()), 4) for c in feats},
        "output_sha256": sha256(out_csv),
        "ranges_reused_from": "scripts/build_physionet2012_cohort.py",
        "n_ranges": len(RANGES),
    }
    Path(f"data/processed/eicu_demo{suffix}_build.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k not in ("missing_rate", "raw_sha256")}, indent=2))
    worst = sorted(info["missing_rate"].items(), key=lambda kv: -kv[1])[:12]
    print("most missing:", worst)


if __name__ == "__main__":
    main()
