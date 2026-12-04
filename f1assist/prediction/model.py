"""Load the saved Milestone 1 podium model (pipeline = imputer + scaler + logistic regression) and
explain single predictions live with the SAME explainer setup as Milestone 1:
  * SHAP: model-agnostic permutation explainer on the full pipeline, probability units,
          Independent masker with the 100 M1 background rows (2003-2019), seed 42.
  * LIME: LimeTabularExplainer on the imputed 2003-2019 rows, discretize_continuous=True,
          random_state=42, num_features=10, num_samples=5000.
Nothing is fitted here: the model is only loaded from models/.
"""
from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ..config import MODELS_DIR

warnings.filterwarnings("ignore")


@lru_cache(maxsize=1)
def load():
    meta = json.load(open(os.path.join(MODELS_DIR, "metadata.json"), encoding="utf-8"))
    pipe = joblib.load(os.path.join(MODELS_DIR, "podium_pipeline.joblib"))
    background = pd.read_csv(os.path.join(MODELS_DIR, "shap_background.csv"))[meta["features"]]
    lime_train = pd.read_csv(os.path.join(MODELS_DIR, "lime_training.csv"))[meta["features"]]
    global_imp = pd.read_csv(os.path.join(MODELS_DIR, "shap_global_importance.csv"))
    return pipe, meta, background, lime_train, global_imp


def features() -> list[str]:
    return load()[1]["features"]


def threshold() -> float:
    return float(load()[1]["threshold"])


def _frame(row: dict) -> pd.DataFrame:
    feats = features()
    return pd.DataFrame([[np.nan if row.get(f) is None else float(row[f]) for f in feats]], columns=feats)


def predict(row: dict) -> dict:
    pipe, meta, *_ = load()
    p = float(pipe.predict_proba(_frame(row))[0, 1])
    return {"probability": p, "podium": p >= meta["threshold"], "threshold": meta["threshold"]}


@lru_cache(maxsize=1)
def _shap_explainer():
    import shap
    pipe, meta, background, *_ = load()
    feats = meta["features"]
    predict_p = lambda X: pipe.predict_proba(pd.DataFrame(X, columns=feats))[:, 1]   # noqa: E731
    return shap.Explainer(predict_p, shap.maskers.Independent(background), feature_names=feats, seed=meta["random_state"])


def shap_local(row: dict) -> dict:
    exp = _shap_explainer()(_frame(row))
    vals = exp.values[0]
    base = float(np.atleast_1d(exp.base_values)[0])
    contrib = {f: float(v) for f, v in zip(features(), vals)}
    return {"base_value": base, "contributions": contrib, "explanation": exp[0]}


@lru_cache(maxsize=1)
def _lime_explainer():
    import lime.lime_tabular
    _, meta, _, lime_train, _ = load()
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=lime_train.values, feature_names=meta["features"], class_names=["no podium", "podium"],
        mode="classification", discretize_continuous=True, random_state=meta["random_state"])


def lime_local(row: dict) -> dict:
    pipe, meta, *_ = load()
    feats = meta["features"]
    medians = pd.Series(meta["imputer_medians"])
    x = _frame(row).iloc[0].fillna(medians[feats])        # LIME cannot take NaN: same imputation as the pipeline (M1)
    fn = lambda a: pipe.predict_proba(pd.DataFrame(a, columns=feats))   # noqa: E731
    exp = _lime_explainer().explain_instance(x.values, fn, num_features=10, num_samples=5000)
    return {"weights": exp.as_list(), "score": float(exp.score), "local_pred": float(exp.local_pred[0])}


def global_importance(top: int = 8) -> list[dict]:
    gi = load()[4].sort_values("mean_abs_shap", ascending=False).head(top)
    return [{"feature": r.feature, "mean_abs_shap": float(r.mean_abs_shap)} for r in gi.itertuples()]
