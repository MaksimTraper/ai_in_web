# -*- coding: utf-8 -*-
"""Локальный ``CausalLinks`` — тот же контракт, что у ``vendor.flow.CausalLinks``.

Нужен, чтобы каталоги и DAG из ``npl_modules`` импортировались без xgboost
(вендор ``flow.py`` тянет xgboost на верхнем уровне).
"""


class CausalLinks(object):
    """Причинно-следственные связи: причины и следствия — имена фичей."""

    def __init__(self):
        """Пустой список троек ``(causes, effects, models)``."""
        self.items = []

    def add_causes_effects(self, causes, effects, models=None):
        """Добавить рёбра causes -> effects."""
        if models is None:
            models = []
        if not isinstance(causes, list):
            causes = [causes]
        if not isinstance(effects, list):
            effects = [effects]
        if not isinstance(models, list):
            models = [models]
        self.items.append((causes, effects, models))
