"""OOF-стекинг доменов: XGB модуля -> мета-XGB -> P(NPL 5+).

Классы ниже держат обученные бустеры. Их функции ``f`` потом вешаются
на узлы Shapley Flow (score_* и score_meta).
"""

from typing import Any, Dict, List, Optional  # noqa: F401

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


class BaseModelSpec(object):
    """Один доменный скорер стекинга.

    Attributes
    ----------
    domain : str
        Имя модуля (finance, claims, ...).
    features : list of str
        Колонки, которые ест этот XGB.
    booster : xgboost.Booster
        Модель, обученная на всей выборке (для объяснения).
    oof_pred : ndarray
        Out-of-fold предсказания (честный AUC и вход меты).
    auc : float
        OOF ROC-AUC модуля.
    """

    def __init__(self, domain, features, booster, oof_pred, auc):
        # type: (str, List[str], xgb.Booster, np.ndarray, float) -> None
        """Собрать спеку доменной модели: full-fit бустер + OOF-вектор + AUC."""
        self.domain = domain
        self.features = features
        self.booster = booster
        self.oof_pred = oof_pred
        self.auc = auc

    def predict(self, X):
        # type: (pd.DataFrame) -> np.ndarray
        """P(NPL) по фичам этого модуля (full-fit бустер)."""
        dm = xgb.DMatrix(X[self.features])
        return self.booster.predict(dm)


class StackingResult(object):
    """Результат ``fit_stacking``: шесть модулей + мета.

    Attributes
    ----------
    specs : list of BaseModelSpec
        Доменные модели.
    meta_booster : xgboost.Booster
        Мета-модель по score_* (+ zone).
    meta_features : list of str
        Имена входов меты.
    oof_meta : ndarray
        OOF P(NPL) меты.
    y : ndarray
        Целевая NPL_5+.
    auc_meta : float
        OOF AUC стекинга.
    auc_table : DataFrame
        Сводная таблица AUC.
    X_enriched : DataFrame
        Исходные фичи плюс score_* и score_meta.
    """

    def __init__(self, specs, meta_booster, meta_features, oof_meta, y,
                 auc_meta, auc_table, X_enriched):
        # type: (List[BaseModelSpec], xgb.Booster, List[str], np.ndarray, np.ndarray, float, pd.DataFrame, pd.DataFrame) -> None
        """Упаковать шесть доменных моделей, мету, OOF-метки и обогащённую таблицу."""
        self.specs = specs
        self.meta_booster = meta_booster
        self.meta_features = meta_features
        self.oof_meta = oof_meta
        self.y = y
        self.auc_meta = auc_meta
        self.auc_table = auc_table
        self.X_enriched = X_enriched


def _fit_booster(X, y, rounds=80):
    # type: (pd.DataFrame, np.ndarray, int) -> xgb.Booster
    """Обучить один XGB на матрице ``X`` и метке ``y``."""
    return xgb.train(XGB_PARAMS, xgb.DMatrix(X, label=y), num_boost_round=rounds)


def fit_stacking(X, n_splits=4, seed=7):
    # type: (pd.DataFrame, int, int) -> StackingResult
    """Доменные XGB и мета с OOF-предсказаниями.

    OOF нужен, чтобы score_* в мете не были in-sample. На граф Shapley Flow
    вешаем full-fit бустеры, в таблицу клиентов — OOF, как в проде.

    Args:
        X (DataFrame): L1-признаки и колонка ``NPL_5+``.
        n_splits (int): фолды StratifiedKFold.
        seed (int): seed фолдов.

    Returns:
        StackingResult: ``specs``, ``meta_booster``, ``X_enriched``, AUC.
    """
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
        spec = BaseModelSpec(domain=domain, features=cols, booster=full,
                             oof_pred=pred, auc=auc)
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


def create_booster_f(parents, booster):
    # type: (List[str], xgb.Booster) -> Any
    """Обернуть XGB в ``f(*args)`` для узла Shapley Flow.

    Args:
        parents (list of str): порядок колонок = порядок ``Node.args``.
        booster: обученный ``xgboost.Booster``.

    Returns:
        callable: ``f(*args) -> ndarray`` предсказаний.
    """
    def f_(*args):
        # Graph передаёт значения родителей в том же порядке, что ``parents``.
        frame = pd.DataFrame({n: np.asarray(args[i]).ravel() for i, n in enumerate(parents)})
        return booster.predict(xgb.DMatrix(frame[parents]))

    return f_
