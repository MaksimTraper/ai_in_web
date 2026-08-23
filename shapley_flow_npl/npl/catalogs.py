"""Каталоги признаков шести доменов NPL-стекинга.

Имена и состав — ровно из ``npl_modules`` (боевой DAG Shapley-Flow).
``is_fzn_risk_segm`` общий для пяти L1-модулей: один узел графа.
Meta-признаки (горизонты pred_* и zone) не входят в L1-матрицу.
"""

from typing import Any, Dict, List, Optional, Set, Tuple  # noqa: F401

from npl_modules import (
    CLAIMS_MODEL_FEATURES,
    CLIENT_ENV_MODEL_FEATURES,
    CREDIT_HISTORY_MODEL_FEATURES,
    FINANCE_MODEL_FEATURES,
    META_MODEL_FEATURES,
    PROJECT_RP_MODEL_FEATURES,
    TRANSACTIONS_MODEL_FEATURES,
)

WINDOWS = (3, 6, 12)
SHARED_RISK = "is_fzn_risk_segm"

DOMAIN_ORDER = [
    "finance",
    "claims",
    "credit_history",
    "transactions",
    "client_environment",
    "project_rp",
]

_MODULE_FEATURES = {
    "finance": list(FINANCE_MODEL_FEATURES),
    "claims": list(CLAIMS_MODEL_FEATURES),
    "credit_history": list(CREDIT_HISTORY_MODEL_FEATURES),
    "transactions": list(TRANSACTIONS_MODEL_FEATURES),
    "client_environment": list(CLIENT_ENV_MODEL_FEATURES),
    "project_rp": list(PROJECT_RP_MODEL_FEATURES),
}


def module_features():
    # type: () -> Dict[str, List[str]]
    """Словарь ``домен -> колонки`` (боевые ``*_MODEL_FEATURES``).

    Returns:
        dict: ключи ``DOMAIN_ORDER``, значения — списки имён L1.
    """
    return dict((k, list(v)) for k, v in _MODULE_FEATURES.items())


def all_unique(feats=None):
    # type: (Optional[Dict[str, List[str]]]) -> List[str]
    """Уникальные L1-колонки в порядке ``DOMAIN_ORDER``.

    Args:
        feats: словарь домен→колонки; по умолчанию ``module_features()``.

    Returns:
        list of str: без дублей (``is_fzn_risk_segm`` один раз).
    """
    feats = feats if feats is not None else module_features()
    seen = set()  # type: Set[str]
    ordered = []  # type: List[str]
    for domain in DOMAIN_ORDER:
        for col in feats[domain]:
            if col not in seen:
                seen.add(col)
                ordered.append(col)
    return ordered


def all_feature_names():
    # type: () -> List[str]
    """Уникальные L1-признаки из ``npl_modules`` (без pad_feat).

    Returns:
        list of str: 506 уникальных L1 на полном каталоге.
    """
    return all_unique()


def meta_feature_names():
    # type: () -> List[str]
    """Входы meta-слоя: горизонты pred_* и зона.

    Returns:
        list of str: 16 имён из ``META_MODEL_FEATURES``.
    """
    return list(META_MODEL_FEATURES)


def score_name(domain):
    # type: (str) -> str
    """Имя доменного скора: ``score_{domain}``.

    Args:
        domain (str): finance / claims / ...

    Returns:
        str: например ``score_finance``.
    """
    return "score_{0}".format(domain)


def score_names():
    # type: () -> List[str]
    """Шесть имён доменных скоров в порядке ``DOMAIN_ORDER``.

    Returns:
        list of str: ``score_finance`` … ``score_project_rp``.
    """
    return [score_name(d) for d in DOMAIN_ORDER]


def target_name():
    # type: () -> str
    """Имя цели: ``NPL_5+``.

    Returns:
        str
    """
    return "NPL_5+"


# Ground-truth драйверы синтетики — только имена из боевых каталогов.
DRIVERS = [
    "cnt_fact_oper",
    "days_of_delay_sum_sum_6",
    "stage_code_1",
    "restr_max_3",
    "prvsn_rate_median",
    "paidmoney_rel_ssud_zad_rub",
    "dynamic_oborot_act",
    "counterparties_quantity",
    "debt_on_assets",
    "proceeds_by_q_ltm_rel_prev_q_4",
    "cash_curr_year",
    "base1_otv",
    "escrow_fact_dev_plan",
    "is_fzn_risk_segm",
    "zone",
]

SOURCE_DRIVERS = {
    "cnt_fact_oper",
    "stage_code_1",
    "is_fzn_risk_segm",
    "zone",
    "cash_curr_year",
}
SINK_DRIVERS = {"paidmoney_rel_ssud_zad_rub", "escrow_fact_dev_plan"}


# Алиасы, которые импортируют stacking / flow_utils.


def driver_module():
    # type: () -> Dict[str, str]
    """Карта ground-truth драйвера на домен (для recovery).

    Returns:
        dict: имя драйвера → домен; ``zone`` и ``is_fzn_risk_segm``
        относятся к ``client_environment``.
    """
    feats = module_features()
    mapping = {}  # type: Dict[str, str]
    for domain, cols in feats.items():
        for col in cols:
            if col in DRIVERS:
                mapping.setdefault(col, domain)
    mapping["zone"] = "client_environment"
    mapping["is_fzn_risk_segm"] = "client_environment"
    return mapping
