"""OOF domain stacking: per-module XGB → meta XGB → P(NPL 5+)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from npl.catalogs import DOMAIN_ORDER, module_features, score_name, target_name


XGB_PARAMS = {
    "eta": 0.08,
    "max_depth": 3,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "verbosity": 0,
    "nthread": 4,
}


@dataclass
class BaseModelSpec:
    domain: str
    features: list[str]
    booster: xgb.Booster
    oof_pred: np.ndarray
    auc: float

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dm = xgb.DMatrix(X[self.features])
        return self.booster.predict(dm)


@dataclass
class StackingResult:
    specs: list[BaseModelSpec]
    meta_booster: xgb.Booster
    meta_features: list[str]
    oof_meta: np.ndarray
    y: np.ndarray
    auc_meta: float
    auc_table: pd.DataFrame
    X_enriched: pd.DataFrame


def _fit_booster(X: pd.DataFrame, y: np.ndarray, rounds: int = 80) -> xgb.Booster:
    return xgb.train(XGB_PARAMS, xgb.DMatrix(X, label=y), num_boost_round=rounds)


def fit_stacking(X: pd.DataFrame, n_splits: int = 4, seed: int = 7) -> StackingResult:
    y = X[target_name()].to_numpy()
    feats = module_features()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof = {d: np.zeros(len(X)) for d in DOMAIN_ORDER}
    for tr, va in skf.split(X, y):
        for domain in DOMAIN_ORDER:
            cols = feats[domain]
            booster = _fit_booster(X.iloc[tr][cols], y[tr])
            oof[domain][va] = booster.predict(xgb.DMatrix(X.iloc[va][cols]))

    specs = []
    rows = []
    X_enr = X.copy()
    for domain in DOMAIN_ORDER:
        cols = feats[domain]
        full = _fit_booster(X[cols], y)
        pred = oof[domain]
        auc = float(roc_auc_score(y, pred))
        spec = BaseModelSpec(domain=domain, features=cols, booster=full, oof_pred=pred, auc=auc)
        specs.append(spec)
        X_enr[score_name(domain)] = pred
        rows.append({"domain": domain, "n_features": len(cols), "auc_oof": auc})

    meta_cols = [score_name(d) for d in DOMAIN_ORDER]
    if "zone" in X_enr.columns:
        meta_cols = meta_cols + ["zone"]

    oof_meta = np.zeros(len(X))
    for tr, va in skf.split(X_enr, y):
        booster = _fit_booster(X_enr.iloc[tr][meta_cols], y[tr], rounds=60)
        oof_meta[va] = booster.predict(xgb.DMatrix(X_enr.iloc[va][meta_cols]))

    meta_full = _fit_booster(X_enr[meta_cols], y, rounds=60)
    auc_meta = float(roc_auc_score(y, oof_meta))
    rows.append({"domain": "meta", "n_features": len(meta_cols), "auc_oof": auc_meta})
    X_enr["score_meta"] = oof_meta

    return StackingResult(
        specs=specs,
        meta_booster=meta_full,
        meta_features=meta_cols,
        oof_meta=oof_meta,
        y=y,
        auc_meta=auc_meta,
        auc_table=pd.DataFrame(rows),
        X_enriched=X_enr,
    )


def create_booster_f(parents: list[str], booster: xgb.Booster):
    def f_(*args):
        frame = pd.DataFrame({n: np.asarray(args[i]).ravel() for i, n in enumerate(parents)})
        return booster.predict(xgb.DMatrix(frame[parents]))

    return f_
