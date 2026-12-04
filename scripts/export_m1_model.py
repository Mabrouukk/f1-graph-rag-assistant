"""Export the Milestone 1 podium model to files (run ONCE, offline).

Milestone 1 trained the model inside a notebook and never saved it. Milestone 3 must
*load* the saved model and its preprocessing from file and must not retrain inside the
application. This script therefore executes the original Milestone 1 notebook
(`milestone1/f1_podium_prediction.ipynb`, unchanged) cell by cell, exactly as written,
and then saves what the notebook produced:

    models/podium_pipeline.joblib     the fitted sklearn Pipeline (imputer + scaler + logistic regression)
    models/metadata.json              features, groups, threshold, split, test metrics, input ranges
    models/shap_background.csv        the 100 background rows of the M1 permutation-SHAP explainer
    models/lime_training.csv          the imputed 2003-2019 rows used by the M1 LIME explainer
    models/shap_global_importance.csv mean |SHAP| per feature on 300 test rows (M1 section 12.2)
    models/modeling_table.csv         the leakage-safe feature table (one row per driver per race)
    models/history.csv                per-row outcomes needed to compute form for unseen races
    models/constructor_history.csv    per-team-per-race outcomes (constructor form)
    models/standings_before.csv       championship standings after each round (for "before the race")

The app (f1assist/prediction) only loads these files.
"""
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(ROOT, "milestone1", "f1_podium_prediction.ipynb")
OUT = os.path.join(ROOT, "models")
RUN_DIR = os.path.join(ROOT, "build", "m1_run")      # notebook writes figures here (git-ignored)

# Decision documented in the M1 report: the training window starts in 1994.
M1_TRAIN_START = 1994


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RUN_DIR, exist_ok=True)
    os.chdir(RUN_DIR)

    nb = json.load(open(NB_PATH, encoding="utf-8"))
    cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]

    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: plt.close("all")
    ns = {"__name__": "__m1__"}
    t0 = time.time()
    for i, src in enumerate(cells):
        # The training-window experiment can pick 1981 instead of 1994 with newer library
        # versions (both within 0.002 PR-AUC, see the M1 README). We keep the M1 decision.
        if "TRAIN_START = int(mean_by_start.idxmax())" in src:
            src = src.replace("TRAIN_START = int(mean_by_start.idxmax())",
                              f"TRAIN_START = int(mean_by_start.idxmax())\n"
                              f"if TRAIN_START != {M1_TRAIN_START}:\n"
                              f"    print('note: experiment picked', TRAIN_START, '-> keeping the M1 decision {M1_TRAIN_START}')\n"
                              f"TRAIN_START = {M1_TRAIN_START}")
        try:
            exec(compile(src, f"<m1 cell {i}>", "exec"), ns)
        except Exception as exc:  # noqa: BLE001
            print(f"cell {i} failed: {exc!r}")
            raise
        plt.close("all")
    print(f"notebook executed in {time.time() - t0:.0f}s")

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    FEATURES = ns["FEATURES"]
    final_pipe = ns["final_pipe"]
    thr = float(ns["FINAL_THRESHOLD"])
    X_test, y_test = ns["X_test"], ns["y_test"]
    p_test = final_pipe.predict_proba(X_test)[:, 1]
    test_metrics = {"PR-AUC": float(average_precision_score(y_test, p_test)),
                    "ROC-AUC": float(roc_auc_score(y_test, p_test)),
                    "F1": float(f1_score(y_test, (p_test >= thr).astype(int)))}
    print("best model:", ns["BEST_MODEL"], "| threshold", round(thr, 4), "| test", {k: round(v, 4) for k, v in test_metrics.items()})

    joblib.dump(final_pipe, os.path.join(OUT, "podium_pipeline.joblib"))
    ns["background"].to_csv(os.path.join(OUT, "shap_background.csv"), index=False)
    ns["train_imputed"].to_csv(os.path.join(OUT, "lime_training.csv"), index=False)
    ns["shap_imp"].rename("mean_abs_shap").rename_axis("feature").reset_index().to_csv(
        os.path.join(OUT, "shap_global_importance.csv"), index=False)

    mt = ns["modeling_table"].copy()
    fe = ns["fe"]
    extra = fe[["raceId", "driverId", "positionOrder", "grid", "status", "circuitId"]]
    mt = mt.merge(extra, on=["raceId", "driverId"], how="left")
    mt["date"] = pd.to_datetime(mt["date"]).dt.strftime("%Y-%m-%d")
    mt.to_csv(os.path.join(OUT, "modeling_table.csv"), index=False)

    hist = fe[["raceId", "date", "year", "round", "driverId", "constructorId", "podium", "finish_pct", "dnf", "mech_dnf"]].copy()
    hist["date"] = pd.to_datetime(hist["date"]).dt.strftime("%Y-%m-%d")
    hist.to_csv(os.path.join(OUT, "history.csv"), index=False)
    con = ns["con_race"][["raceId", "constructorId", "date", "con_podium", "con_finish", "con_mech"]].copy()
    con["date"] = pd.to_datetime(con["date"]).dt.strftime("%Y-%m-%d")
    con.to_csv(os.path.join(OUT, "constructor_history.csv"), index=False)

    ds, cs = ns["ds"], ns["cs"]
    ds.to_csv(os.path.join(OUT, "standings_before.csv"), index=False)
    cs.to_csv(os.path.join(OUT, "constructor_standings_before.csv"), index=False)

    # input ranges for the manual form, justified from the data (all modeling rows in the M1 window 1994-2024)
    window = mt[mt["year"] >= M1_TRAIN_START]
    ranges = {}
    for f in FEATURES:
        s = window[f].dropna()
        ranges[f] = {"min": float(s.min()), "max": float(s.max()), "p01": float(s.quantile(0.01)),
                     "p50": float(s.median()), "p99": float(s.quantile(0.99)), "missing_share": float(window[f].isna().mean())}
    imputer = final_pipe.named_steps["prep"].named_steps["impute"]
    meta = {
        "model": ns["BEST_MODEL"], "threshold": thr, "features": FEATURES, "feature_groups": ns["FEATURE_GROUPS"],
        "train_seasons": [M1_TRAIN_START, int(ns["TRAIN_END"])], "validation_seasons": list(ns["VAL_YEARS"]),
        "test_seasons": [int(ns["TEST_START"]), int(mt["year"].max())], "test_metrics": test_metrics,
        "imputer_medians": dict(zip(FEATURES, map(float, imputer.statistics_))),
        "ranges_1994_2024": ranges, "random_state": int(ns["RANDOM_STATE"]),
        "shap": {"explainer": "shap.Explainer(predict_p, shap.maskers.Independent(background)) = permutation SHAP",
                 "background": "100 training rows from 2003-2019, sample(random_state=42)", "seed": 42},
        "lime": {"discretize_continuous": True, "num_features": 10, "num_samples": 5000, "random_state": 42},
        "library_versions": {"sklearn": __import__("sklearn").__version__, "pandas": pd.__version__,
                             "numpy": np.__version__, "shap": __import__("shap").__version__},
    }
    json.dump(meta, open(os.path.join(OUT, "metadata.json"), "w", encoding="utf-8"), indent=2)
    print("saved to", OUT)


if __name__ == "__main__":
    sys.exit(main())
