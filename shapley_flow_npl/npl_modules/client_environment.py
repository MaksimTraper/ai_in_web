"""
Модуль №5 — Окружение клиента (client_environment).

Сетевые метрики контрагентов (кредит/дебет), contagion risk для Shapley Flow.
"""
from typing import Dict, List, Optional

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

CLIENT_ENV_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {"inn": "ИНН", "date": "Дата"},
    "Окружение клиента": {
        "cr_cnt_fact_oper_mean": "Среднее кол-во просрочек в связях по кредиту (6 мес.)",
        "cr_is_25_26_count_rel_prev_1": "Связи с рейтингом 25/26 (кредит) / пред. месяц",
        "cr_is_25_26_mean": "Доля связей с рейтингом 25/26 по кредиту",
        "cr_is_25_26_mean_rel_prev_12": "Доля 25/26 (кредит) / 12 мес. назад",
        "cr_is_black_red_zone_mean": "Доля связей красная+черная зона (кредит)",
        "cr_is_black_red_zone_mean_rel_prev_1": "Доля красн.+черн. зона (кредит) / пред. месяц",
        "cr_is_black_zone_mean": "Доля связей черная зона (кредит)",
        "cr_is_red_zone_mean": "Доля связей красная зона (кредит)",
        "cr_kat_kr_ris_mean_rel_prev_1": "Средний рейтинг контрагентов (кредит) / пред. месяц",
        "cr_mean_cnt": "Среднее кол-во транзакций в связях по кредиту",
        "cr_rolling_restruct_default_mean": "Доля дефолтной реструктуризации в связях (кредит, 3 мес.)",
        "cr_rolling_restruct_prolongation_mean": "Доля пролонгации в связях (кредит, 3 мес.)",
        "cr_rolling_restruct_prolongation_mean_rel_prev_3": "Пролонгация (кредит) / 3 мес. назад",
        "cr_weighed_cnt_fact_oper_max": "Взвеш. max просрочек в связях (кредит, 6 мес.)",
        "cr_weighed_cnt_fact_oper_mean": "Взвеш. среднее просрочек (кредит, 6 мес.)",
        "cr_weighed_is_25_26_max": "Взвеш. max связей 25/26 (кредит)",
        "cr_weighed_is_25_26_sum": "Доля оборота контрагентов 25/26 от кредитного оборота",
        "cr_weighed_is_black_red_zone_sum": "Доля оборота контрагентов красн.+черн. зона (кредит)",
        "cr_weighed_is_black_zone_max": "Взвеш. max связей черная зона (кредит)",
        "cr_weighed_is_red_zone_max": "Взвеш. max связей красная зона (кредит)",
        "cr_weighed_is_red_zone_max_rel_prev_1": "Взвеш. max красная зона (кредит) / пред. месяц",
        "cr_weighed_is_red_zone_sum": "Доля оборота контрагентов красная зона (кредит)",
        "cr_weighed_kat_kr_ris_max_rel_prev_1": "Взвеш. max рейтинг (кредит) / пред. месяц",
        "cr_weighed_kat_kr_ris_mean_rel_prev_1": "Взвеш. средний рейтинг (кредит) / пред. месяц",
        "cr_weighed_rolling_restruct_default_max": "Взвеш. max дефолтной реструктуризации (кредит)",
        "cr_weighed_rolling_restruct_prolongation_mean_rel_prev_3": "Взвеш. пролонгация (кредит) / 3 мес.",
        "dt_cnt_fact_oper_mean": "Среднее кол-во просрочек в связях по дебету (6 мес.)",
        "dt_is_25_26_mean": "Доля связей с рейтингом 25/26 по дебету",
        "dt_is_black_red_zone_mean": "Доля связей красная+черная зона (дебет)",
        "dt_is_black_red_zone_mean_rel_prev_12": "Доля красн.+черн. зона (дебет) / 12 мес.",
        "dt_is_black_zone_mean": "Доля связей черная зона (дебет)",
        "dt_is_black_zone_mean_rel_prev_1": "Доля черная зона (дебет) / пред. месяц",
        "dt_is_red_zone_mean": "Доля связей красная зона (дебет)",
        "dt_kat_kr_ris_mean": "Средний рейтинг контрагентов (дебет)",
        "dt_kat_kr_ris_mean_rel_prev_1": "Средний рейтинг (дебет) / пред. месяц",
        "dt_mean_cnt": "Среднее кол-во транзакций в связях по дебету",
        "dt_mean_inn_weight": "Средний вес связи (расходы, 3 мес.)",
        "dt_rolling_restruct_default_mean": "Доля дефолтной реструктуризации (дебет, 3 мес.)",
        "dt_rolling_restruct_prolongation_mean_rel_prev_3": "Пролонгация (дебет) / 3 мес. назад",
        "dt_total_connections": "Общее кол-во связей по дебету",
        "dt_weighed_cnt_fact_oper_max": "Взвеш. max просрочек (дебет, 6 мес.)",
        "dt_weighed_cnt_fact_oper_mean": "Взвеш. среднее просрочек (дебет, 6 мес.)",
        "dt_weighed_is_25_26_count": "Взвеш. кол-во связей 25/26 (дебет)",
        "dt_weighed_is_25_26_count_rel_prev_1": "Взвеш. 25/26 (дебет) / пред. месяц",
        "dt_weighed_is_25_26_max": "Взвеш. max 25/26 (дебет)",
        "dt_weighed_is_25_26_max_rel_prev_1": "Взвеш. max 25/26 (дебет) / пред. месяц",
        "dt_weighed_is_25_26_sum": "Доля дебетового оборота контрагентов 25/26",
        "dt_weighed_is_black_red_zone_max": "Взвеш. max красн.+черн. зона (дебет)",
        "dt_weighed_is_black_red_zone_sum": "Доля оборота красн.+черн. зона (дебет)",
        "dt_weighed_is_black_zone_max": "Взвеш. max черная зона (дебет)",
        "dt_weighed_is_red_zone_max": "Взвеш. max красная зона (дебет)",
        "dt_weighed_is_red_zone_max_rel_prev_12": "Взвеш. max красная зона (дебет) / 12 мес.",
        "dt_weighed_is_red_zone_sum": "Доля оборота красная зона (дебет)",
        "dt_weighed_kat_kr_ris_max": "Взвеш. max рейтинг (дебет)",
        "dt_weighed_kat_kr_ris_mean": "Взвеш. средний рейтинг (дебет)",
        "dt_weighed_rolling_restruct_default_mean": "Взвеш. дефолтная реструктуризация (дебет)",
        "dt_weighed_rolling_restruct_prolongation_max": "Взвеш. max пролонгация (дебет)",
    },
    "Существенные контрагенты": {
        "partner_signal_credit_decrease_cnt_rel_mean_6": "Сущ. контрагенты: снижение поступлений / ср. 6 мес.",
        "partner_signal_debit_decrease_cnt_rel_prev_6": "Сущ. контрагенты: снижение расходных платежей / 6 мес.",
        "partner_signal_credit_new_cnt_rel_mean_6": "Новые сущ. контрагенты по доходам / ср. 6 мес.",
    },
    "Риск сегменты": {
        "is_fzn_risk_segm": "Сегмент ФЖН",
    },
}

METADATA_FEATURES = {"inn", "date"}

CLIENT_ENV_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in CLIENT_ENV_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

CLIENT_ENV_CLUSTERS: Dict[str, List[str]] = {
    "Сеть кредит (доходы от контрагентов)": [
        "cr_mean_cnt", "cr_cnt_fact_oper_mean", "cr_weighed_cnt_fact_oper_mean",
        "cr_weighed_cnt_fact_oper_max", "cr_is_25_26_mean", "cr_is_25_26_count_rel_prev_1",
        "cr_is_25_26_mean_rel_prev_12", "cr_weighed_is_25_26_sum", "cr_weighed_is_25_26_max",
        "cr_kat_kr_ris_mean_rel_prev_1", "cr_weighed_kat_kr_ris_mean_rel_prev_1",
        "cr_weighed_kat_kr_ris_max_rel_prev_1",
    ],
    "Зоны риска — кредит": [
        "cr_is_red_zone_mean", "cr_is_black_zone_mean", "cr_is_black_red_zone_mean",
        "cr_is_black_red_zone_mean_rel_prev_1", "cr_weighed_is_red_zone_sum",
        "cr_weighed_is_black_red_zone_sum", "cr_weighed_is_red_zone_max",
        "cr_weighed_is_red_zone_max_rel_prev_1", "cr_weighed_is_black_zone_max",
    ],
    "Реструктуризация — кредит": [
        "cr_rolling_restruct_default_mean", "cr_rolling_restruct_prolongation_mean",
        "cr_rolling_restruct_prolongation_mean_rel_prev_3",
        "cr_weighed_rolling_restruct_default_max",
        "cr_weighed_rolling_restruct_prolongation_mean_rel_prev_3",
    ],
    "Сеть дебет (расходы на контрагентов)": [
        "dt_total_connections", "dt_mean_cnt", "dt_mean_inn_weight",
        "dt_cnt_fact_oper_mean", "dt_weighed_cnt_fact_oper_mean", "dt_weighed_cnt_fact_oper_max",
        "dt_is_25_26_mean", "dt_kat_kr_ris_mean", "dt_kat_kr_ris_mean_rel_prev_1",
        "dt_weighed_is_25_26_count", "dt_weighed_is_25_26_sum",
        "dt_weighed_is_25_26_max", "dt_weighed_is_25_26_max_rel_prev_1",
        "dt_weighed_is_25_26_count_rel_prev_1", "dt_weighed_kat_kr_ris_max",
        "dt_weighed_kat_kr_ris_mean",
    ],
    "Зоны риска — дебет": [
        "dt_is_red_zone_mean", "dt_is_black_zone_mean", "dt_is_black_red_zone_mean",
        "dt_is_black_red_zone_mean_rel_prev_12", "dt_is_black_zone_mean_rel_prev_1",
        "dt_weighed_is_red_zone_sum", "dt_weighed_is_black_red_zone_sum",
        "dt_weighed_is_red_zone_max", "dt_weighed_is_red_zone_max_rel_prev_12",
        "dt_weighed_is_black_red_zone_max", "dt_weighed_is_black_zone_max",
    ],
    "Реструктуризация — дебет": [
        "dt_rolling_restruct_default_mean",
        "dt_rolling_restruct_prolongation_mean_rel_prev_3",
        "dt_weighed_rolling_restruct_default_mean",
        "dt_weighed_rolling_restruct_prolongation_max",
    ],
    "Существенные контрагенты (сигналы)": [
        "partner_signal_credit_new_cnt_rel_mean_6",
        "partner_signal_credit_decrease_cnt_rel_mean_6",
        "partner_signal_debit_decrease_cnt_rel_prev_6",
    ],
    "Риск-сегменты": ["is_fzn_risk_segm"],
}


def build_client_environment_causal_links() -> CausalLinks:
    """
    Causal graph: contagion через сеть контрагентов.

    cr_* — связи по кредиту (контрагенты-плательщики)
    dt_* — связи по дебету (контрагенты-получатели)
    """
    links = CausalLinks()

    # --- Credit network ---
    links.add_causes_effects("cr_mean_cnt", [
        "cr_cnt_fact_oper_mean", "cr_weighed_cnt_fact_oper_mean",
        "cr_weighed_is_25_26_sum",
    ])
    links.add_causes_effects(
        ["cr_is_red_zone_mean", "cr_is_black_zone_mean"],
        ["cr_is_black_red_zone_mean", "cr_weighed_is_black_red_zone_sum"],
    )
    links.add_causes_effects("cr_is_black_red_zone_mean", [
        "cr_is_black_red_zone_mean_rel_prev_1",
        "cr_weighed_is_red_zone_sum", "cr_weighed_is_red_zone_max",
        "cr_weighed_is_red_zone_max_rel_prev_1", "cr_weighed_is_black_zone_max",
    ])
    links.add_causes_effects("cr_cnt_fact_oper_mean", [
        "cr_weighed_cnt_fact_oper_max", "cr_weighed_cnt_fact_oper_mean",
    ])
    links.add_causes_effects("cr_is_25_26_mean", [
        "cr_is_25_26_count_rel_prev_1", "cr_is_25_26_mean_rel_prev_12",
        "cr_weighed_is_25_26_max", "cr_weighed_is_25_26_sum",
    ])
    links.add_causes_effects("cr_kat_kr_ris_mean_rel_prev_1", [
        "cr_weighed_kat_kr_ris_mean_rel_prev_1", "cr_weighed_kat_kr_ris_max_rel_prev_1",
    ])
    links.add_causes_effects("cr_rolling_restruct_default_mean", [
        "cr_weighed_rolling_restruct_default_max",
    ])
    links.add_causes_effects("cr_rolling_restruct_prolongation_mean", [
        "cr_rolling_restruct_prolongation_mean_rel_prev_3",
        "cr_weighed_rolling_restruct_prolongation_mean_rel_prev_3",
    ])

    # --- Debit network ---
    links.add_causes_effects("dt_total_connections", [
        "dt_mean_cnt", "dt_mean_inn_weight", "dt_weighed_cnt_fact_oper_mean",
    ])
    links.add_causes_effects(
        ["dt_is_red_zone_mean", "dt_is_black_zone_mean"],
        ["dt_is_black_red_zone_mean", "dt_weighed_is_black_red_zone_sum"],
    )
    links.add_causes_effects("dt_is_black_red_zone_mean", [
        "dt_is_black_red_zone_mean_rel_prev_12", "dt_is_black_zone_mean_rel_prev_1",
        "dt_weighed_is_red_zone_sum", "dt_weighed_is_red_zone_max",
        "dt_weighed_is_red_zone_max_rel_prev_12", "dt_weighed_is_black_zone_max",
        "dt_weighed_is_black_red_zone_max",
    ])
    links.add_causes_effects("dt_cnt_fact_oper_mean", [
        "dt_weighed_cnt_fact_oper_max", "dt_weighed_cnt_fact_oper_mean",
    ])
    links.add_causes_effects("dt_is_25_26_mean", [
        "dt_weighed_is_25_26_count", "dt_weighed_is_25_26_sum",
        "dt_weighed_is_25_26_max", "dt_weighed_is_25_26_max_rel_prev_1",
        "dt_weighed_is_25_26_count_rel_prev_1",
    ])
    links.add_causes_effects("dt_kat_kr_ris_mean", [
        "dt_kat_kr_ris_mean_rel_prev_1", "dt_weighed_kat_kr_ris_mean", "dt_weighed_kat_kr_ris_max",
    ])
    links.add_causes_effects("dt_rolling_restruct_default_mean", [
        "dt_weighed_rolling_restruct_default_mean",
    ])
    links.add_causes_effects(
        "dt_rolling_restruct_prolongation_mean_rel_prev_3",
        "dt_weighed_rolling_restruct_prolongation_max",
    )

    # --- Credit <-> Debit contagion (same client) ---
    links.add_causes_effects(
        ["cr_is_black_red_zone_mean", "cr_cnt_fact_oper_mean"],
        ["dt_is_black_red_zone_mean", "dt_cnt_fact_oper_mean"],
    )
    links.add_causes_effects(
        "cr_rolling_restruct_default_mean",
        "dt_weighed_rolling_restruct_default_mean",
    )
    links.add_causes_effects(
        "dt_rolling_restruct_default_mean",
        "cr_weighed_rolling_restruct_default_max",
    )

    # --- Partner signals ---
    links.add_causes_effects("partner_signal_credit_new_cnt_rel_mean_6", [
        "partner_signal_credit_decrease_cnt_rel_mean_6", "cr_mean_cnt",
    ])
    links.add_causes_effects("partner_signal_debit_decrease_cnt_rel_prev_6", [
        "dt_mean_cnt", "dt_weighed_cnt_fact_oper_mean",
    ])

    # --- Segment ---
    links.add_causes_effects("is_fzn_risk_segm", [
        "partner_signal_credit_new_cnt_rel_mean_6", "cr_is_black_red_zone_mean",
    ])

    return links


def build_client_environment_cross_module_links() -> CausalLinks:
    """Кросс-модульные рёбра: просрочка/рейтинг/сеть → сигналы окружения клиента."""
    links = CausalLinks()
    links.add_causes_effects(
        ["cnt_fact_oper", "days_of_delay_sum_sum_6"],
        ["cr_cnt_fact_oper_mean", "dt_cnt_fact_oper_mean"],
    )
    links.add_causes_effects(
        ["kr_rating_25_max_12", "kr_rating_26_max_12"],
        ["cr_is_25_26_mean", "dt_is_25_26_mean"],
    )
    links.add_causes_effects(
        "counterparties_quantity",
        ["dt_total_connections", "cr_mean_cnt", "partner_signal_credit_new_cnt_rel_mean_6"],
    )
    links.add_causes_effects(
        ["restr_max_12", "credit_history_quality"],
        ["cr_rolling_restruct_default_mean", "dt_rolling_restruct_default_mean"],
    )
    links.add_causes_effects(
        "dynamic_oborot_act",
        ["partner_signal_credit_decrease_cnt_rel_mean_6"],
    )
    return links


def build_client_environment_spec(
    n_estimators: int = 100,
    max_depth: int = 4,
    random_state: int = 505,
) -> BaseModelSpec:
    """Спецификация XGB первого уровня для домена «client_environment».

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_client_environment``,
        ``features=CLIENT_ENV_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_client_environment",
        domain="client_environment",
        features=list(CLIENT_ENV_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.85,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def client_environment_catalog_dataframe():
    """Таблица каталога client_environment для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in CLIENT_ENV_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in CLIENT_ENV_CLUSTERS.items() if name in fs),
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
