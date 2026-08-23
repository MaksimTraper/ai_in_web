# -*- coding: utf-8 -*-
"""Конфигурация модулей NPL stacking для Shapley Flow."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_VENDOR = _ROOT / "vendor"
for _p in (str(_VENDOR), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .claims import (
    CLAIMS_CATALOG,
    CLAIMS_CLUSTERS,
    CLAIMS_MODEL_FEATURES,
    CLAIMS_SHARED_WITH_FINANCE,
    build_claims_causal_links,
    build_claims_cross_module_links,
    build_claims_spec,
)
from .client_environment import (
    CLIENT_ENV_CATALOG,
    CLIENT_ENV_CLUSTERS,
    CLIENT_ENV_MODEL_FEATURES,
    build_client_environment_causal_links,
    build_client_environment_cross_module_links,
    build_client_environment_spec,
)
from .credit_history import (
    CREDIT_HISTORY_CATALOG,
    CREDIT_HISTORY_CLUSTERS,
    CREDIT_HISTORY_MODEL_FEATURES,
    CREDIT_HISTORY_SHARED_FEATURES,
    build_credit_history_causal_links,
    build_credit_history_cross_module_links,
    build_credit_history_spec,
)
from .finance import (
    FINANCE_CATALOG,
    FINANCE_CLUSTERS,
    FINANCE_MODEL_FEATURES,
    build_finance_causal_links,
    build_finance_spec,
)
from .transactions import (
    TRANSACTIONS_CATALOG,
    TRANSACTIONS_CLUSTERS,
    TRANSACTIONS_MODEL_FEATURES,
    build_transactions_causal_links,
    build_transactions_cross_module_links,
    build_transactions_spec,
)
from .project_rp import (
    PROJECT_RP_CATALOG,
    PROJECT_RP_CLUSTERS,
    PROJECT_RP_MODEL_FEATURES,
    build_project_rp_causal_links,
    build_project_rp_cross_module_links,
    build_project_rp_spec,
)
from .meta import (
    META_CATALOG,
    META_CLUSTERS,
    META_MODEL_FEATURES,
    SCORE_TO_PRED_PREFIX,
    build_meta_causal_links,
    build_meta_cross_module_links,
    build_meta_spec,
)

ALL_MODULE_BUILDERS = [
    build_finance_spec,
    build_claims_spec,
    build_credit_history_spec,
    build_transactions_spec,
    build_client_environment_spec,
    build_project_rp_spec,
    build_meta_spec,
]

ALL_CAUSAL_LINK_BUILDERS = [
    build_finance_causal_links,
    build_claims_causal_links,
    build_credit_history_causal_links,
    build_transactions_causal_links,
    build_client_environment_causal_links,
    build_project_rp_causal_links,
    build_meta_causal_links,
]

ALL_CROSS_MODULE_LINK_BUILDERS = [
    build_claims_cross_module_links,
    build_credit_history_cross_module_links,
    build_transactions_cross_module_links,
    build_client_environment_cross_module_links,
    build_project_rp_cross_module_links,
    build_meta_cross_module_links,
]


def merge_all_causal_links():
    """Собрать полный экспертный DAG: intra-module + cross-module + meta.

    Источники: ``ALL_CAUSAL_LINK_BUILDERS`` и
    ``ALL_CROSS_MODULE_LINK_BUILDERS``. Дубликаты пар не схлопываются
    здесь — это делает ``npl.causal.causal_edges``.

    Returns:
        CausalLinks: список троек ``(causes, effects, models)`` (~795
        уникальных рёбер после разворота).
    """
    from ._causal_links import CausalLinks

    all_links = CausalLinks()
    for builder in ALL_CAUSAL_LINK_BUILDERS + ALL_CROSS_MODULE_LINK_BUILDERS:
        for causes, effects, models in builder().items:
            all_links.items.append((causes, effects, models))
    return all_links


__all__ = [
    "FINANCE_CATALOG",
    "FINANCE_CLUSTERS",
    "FINANCE_MODEL_FEATURES",
    "build_finance_causal_links",
    "build_finance_spec",
    "CLAIMS_CATALOG",
    "CLAIMS_CLUSTERS",
    "CLAIMS_MODEL_FEATURES",
    "build_claims_causal_links",
    "build_claims_cross_module_links",
    "build_claims_spec",
    "CREDIT_HISTORY_CATALOG",
    "CREDIT_HISTORY_CLUSTERS",
    "CREDIT_HISTORY_MODEL_FEATURES",
    "build_credit_history_causal_links",
    "build_credit_history_cross_module_links",
    "build_credit_history_spec",
    "TRANSACTIONS_CATALOG",
    "TRANSACTIONS_CLUSTERS",
    "TRANSACTIONS_MODEL_FEATURES",
    "build_transactions_causal_links",
    "build_transactions_cross_module_links",
    "build_transactions_spec",
    "CLIENT_ENV_CATALOG",
    "CLIENT_ENV_CLUSTERS",
    "CLIENT_ENV_MODEL_FEATURES",
    "build_client_environment_causal_links",
    "build_client_environment_cross_module_links",
    "build_client_environment_spec",
    "PROJECT_RP_CATALOG",
    "PROJECT_RP_CLUSTERS",
    "PROJECT_RP_MODEL_FEATURES",
    "build_project_rp_causal_links",
    "build_project_rp_cross_module_links",
    "build_project_rp_spec",
    "META_CATALOG",
    "META_CLUSTERS",
    "META_MODEL_FEATURES",
    "SCORE_TO_PRED_PREFIX",
    "build_meta_causal_links",
    "build_meta_cross_module_links",
    "build_meta_spec",
    "ALL_MODULE_BUILDERS",
    "merge_all_causal_links",
]
