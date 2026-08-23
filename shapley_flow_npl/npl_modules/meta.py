"""
Модуль №6 — Meta (прогнозы негатива по доменам + зона клиента).

Вход meta-слоя stacking: horizon-predictions от модулей 1–5 (+ project_rp) и zone.
"""
from typing import Dict, List, Optional

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

# соответствие score первого уровня → pred-признаки meta
SCORE_TO_PRED_PREFIX = {
    "score_finance": "finance_pred",
    "score_claims": "claims_pred",
    "score_credit_history": "credit_history_pred",
    "score_transactions": "transactions_pred",
    "score_client_environment": "client_environment_pred",
    "score_project_rp": "project_rp_pred",
}

META_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {
        "inn": "ИНН",
        "date": "Дата",
        "target": "target (NPL_5+, не в модели)",
    },
    "Прогноз негатива": {
        "claims_pred_0-90": "Прогноз негатива claims, горизонт 0–90 дн.",
        "claims_pred_90-180": "Прогноз негатива claims, горизонт 90–180 дн.",
        "client_environment_pred_0-90": "Прогноз негатива client_environment, 0–90 дн.",
        "client_environment_pred_90-180": "Прогноз негатива client_environment, 90–180 дн.",
        "credit_history_pred_0-90": "Прогноз негатива credit_history, 0–90 дн.",
        "credit_history_pred_90-180": "Прогноз негатива credit_history, 90–180 дн.",
        "finance_pred_0-90": "Прогноз негатива finance, 0–90 дн.",
        "finance_pred_90-180": "Прогноз негатива finance, 90–180 дн.",
        "transactions_pred_0-90": "Прогноз негатива transactions, 0–90 дн.",
        "transactions_pred_90-180": "Прогноз негатива transactions, 90–180 дн.",
        "project_rp_pred_0-90": "Прогноз негатива project_rp, 0–90 дн.",
        "project_rp_pred_90-180": "Прогноз негатива project_rp, 90–180 дн.",
    },
    "Зона по клиенту": {
        "zone": "Текущая зона по клиенту",
        "zone_max_3": "Худшая зона за 3 предыдущих месяца",
        "is_green_zone_mean_3": "Доля зелёной зоны за 3 мес.",
        "is_red_zone_mean_3": "Доля красной зоны за 3 мес.",
    },
}

METADATA_FEATURES = {"inn", "date", "target"}

META_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in META_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

META_CLUSTERS: Dict[str, List[str]] = {
    "Horizon 0–90 (краткосрочный негатив)": [
        "finance_pred_0-90", "claims_pred_0-90", "credit_history_pred_0-90",
        "transactions_pred_0-90", "client_environment_pred_0-90", "project_rp_pred_0-90",
    ],
    "Horizon 90–180 (среднесрочный негатив)": [
        "finance_pred_90-180", "claims_pred_90-180", "credit_history_pred_90-180",
        "transactions_pred_90-180", "client_environment_pred_90-180", "project_rp_pred_90-180",
    ],
    "Зона по клиенту": [
        "zone", "zone_max_3", "is_green_zone_mean_3", "is_red_zone_mean_3",
    ],
}

DOMAINS_WITH_HORIZON = [
    "finance", "claims", "credit_history", "transactions",
    "client_environment", "project_rp",
]


def _pred_short(domain: str) -> str:
    """Имя горизонтального предикта 0–90 дней: ``{domain}_pred_0-90``."""
    return f"{domain}_pred_0-90"


def _pred_long(domain: str) -> str:
    """Имя горизонтального предикта 90–180 дней: ``{domain}_pred_90-180``."""
    return f"{domain}_pred_90-180"


def build_meta_causal_links() -> CausalLinks:
    """
    Causal graph meta-модуля.

    1. Каждый домен: pred_0-90 → pred_90-180 (горизонт).
    2. Кросс-доменный early warning (0–90): finance → credit → transactions → claims.
    3. client_environment contagion → finance/credit preds.
    4. zone → zone_max_3, red/green shares → preds.
    """
    links = CausalLinks()

    # --- 1. Temporal horizon per domain ---
    for dom in DOMAINS_WITH_HORIZON:
        short, long = _pred_short(dom), _pred_long(dom)
        if short in META_MODEL_FEATURES and long in META_MODEL_FEATURES:
            links.add_causes_effects(short, long)

    # --- 2. Cross-domain early warning (0–90) ---
    links.add_causes_effects("finance_pred_0-90", [
        "credit_history_pred_0-90", "transactions_pred_0-90",
    ])
    links.add_causes_effects("credit_history_pred_0-90", [
        "claims_pred_0-90", "finance_pred_90-180",
    ])
    links.add_causes_effects("transactions_pred_0-90", [
        "claims_pred_0-90", "credit_history_pred_90-180",
    ])
    links.add_causes_effects("client_environment_pred_0-90", [
        "finance_pred_0-90", "credit_history_pred_0-90", "transactions_pred_0-90",
    ])
    links.add_causes_effects("project_rp_pred_0-90", [
        "finance_pred_0-90", "credit_history_pred_0-90",
    ])

    # --- 3. Zone → predictions ---
    links.add_causes_effects("zone", [
        "zone_max_3", "is_green_zone_mean_3", "is_red_zone_mean_3",
    ])
    links.add_causes_effects("zone_max_3", [
        "is_red_zone_mean_3", "finance_pred_0-90", "credit_history_pred_0-90",
    ])
    links.add_causes_effects("is_red_zone_mean_3", [
        "finance_pred_90-180", "claims_pred_0-90", "client_environment_pred_0-90",
    ])
    links.add_causes_effects("is_green_zone_mean_3", [
        "is_red_zone_mean_3",
    ])

    return links


def build_meta_cross_module_links() -> CausalLinks:
    """
    score_domain (модели 1–5) → pred_* meta-признаки.
    Подключать при сборке полного графа.
    """
    links = CausalLinks()
    for score_name, prefix in SCORE_TO_PRED_PREFIX.items():
        short = f"{prefix}_0-90"
        long = f"{prefix}_90-180"
        if short in META_MODEL_FEATURES:
            links.add_causes_effects(score_name, short)
        if long in META_MODEL_FEATURES:
            links.add_causes_effects(score_name, long)

    # зона из других модулей
    links.add_causes_effects("is_green_zone_sbl", ["zone", "is_green_zone_mean_3"])
    links.add_causes_effects("sbl_zone", ["zone", "zone_max_3"])
    links.add_causes_effects("stage_code_1", ["zone_max_3", "is_red_zone_mean_3"])
    links.add_causes_effects("cnt_fact_oper", [
        "credit_history_pred_0-90", "finance_pred_0-90",
    ])
    return links


def build_meta_spec(
    n_estimators: int = 80,
    max_depth: int = 3,
    random_state: int = 606,
) -> BaseModelSpec:
    """Спецификация XGB мета-уровня по horizon-pred и zone.

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_meta``,
        ``features=META_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_meta",
        domain="meta",
        features=list(META_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.06,
            subsample=0.9,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def meta_catalog_dataframe():
    """Таблица каталога meta для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in META_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in META_CLUSTERS.items() if name in fs),
                "—",
            )
            rows.append({
                "группа_источник": group,
                "семантический_кластер": cluster,
                "признак": name,
                "описание": desc,
                "в_модели": name not in METADATA_FEATURES,
            })
    return pd.DataFrame(rows)
