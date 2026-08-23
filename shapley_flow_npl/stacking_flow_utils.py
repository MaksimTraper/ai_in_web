# -*- coding: utf-8 -*-
"""Совместимость с ``npl_modules``: спецификация доменной модели.

В оригинальном Shapley-Flow это живёт в ``examples/stacking_flow_utils.py``.
Обучение бустеров в этом репозитории делает ``npl.stacking``; здесь только
описание ``score_name`` / фичей / фабрики XGB, как в модулях.
"""

from typing import Any, Callable, List  # noqa: F401


class BaseModelSpec(object):
    """Спецификация модели первого (или meta) уровня stacking.

    Attributes
    ----------
    score_name : str
        Имя скора, например ``score_finance``.
    domain : str
        Домен (finance, claims, ...).
    features : list of str
        Колонки, которые ест модель.
    factory : callable
        ``lambda: xgb.XGBClassifier(...)``.
    """

    def __init__(self, score_name, domain, features, factory):
        # type: (str, str, List[str], Callable) -> None
        """Запомнить имя скора, домен, список фичей и фабрику XGB."""
        self.score_name = score_name
        self.domain = domain
        self.features = list(features)
        self.factory = factory
