"""
Модуль №7 — Project RP (эскроу, проектное финансирование / ФЖН).

Счета эскроу, покрытие погашений, макропоказатели.
"""
from typing import Dict, List, Optional

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

PROJECT_RP_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {"inn": "ИНН", "date": "Дата"},
    "Счета эскроу": {
        "paidmoney_rel_ssud_zad_rub": "Доля остатков эскроу от ссудной задолженности",
        "paidmoney_rel_mean_3": "Остатки эскроу / среднее 3 мес.",
        "paidmoney_rel_mean_6": "Остатки эскроу / среднее 6 мес.",
        "paidmoney_rel_prev_1": "Остатки эскроу / пред. месяц",
        "paidmoney_rel_prev_3": "Остатки эскроу / 3 мес. назад",
        "escrow_fact_dev_plan": "Факт поступлений на эскроу / план",
        "insufficient_dog_cnt_3": "Договоры с недостаточным эскроу (3 мес.)",
        "sum_deposit_escrow_rel_plan_oper_sum_3": "Зачисления на эскроу / погашения 3 мес.",
        "sum_deposit_escrow_rel_plan_oper_sum_6": "Зачисления на эскроу / погашения 6 мес.",
        "actualprice_rel_plan_oper_sum_6": "Стоимость проданной недвижимости (ДДУ) / погашения 6 мес.",
    },
    "Макропоказатели": {
        "ind_83_1_2_mean_6_rel_prev_1": "Прогноз ликвидности ЦБ (ind_83) / пред. месяц",
        "ind_66_1_2_median_12_rel_prev_6": "Баланс фед. бюджета (ind_66) / 6 мес. назад",
    },
}

METADATA_FEATURES = {"inn", "date"}

PROJECT_RP_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in PROJECT_RP_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

PROJECT_RP_CLUSTERS: Dict[str, List[str]] = {
    "Остатки эскроу": [
        "paidmoney_rel_prev_1", "paidmoney_rel_prev_3",
        "paidmoney_rel_mean_3", "paidmoney_rel_mean_6",
        "paidmoney_rel_ssud_zad_rub",
    ],
    "Покрытие погашений (эскроу vs plan)": [
        "escrow_fact_dev_plan", "insufficient_dog_cnt_3",
        "sum_deposit_escrow_rel_plan_oper_sum_3", "sum_deposit_escrow_rel_plan_oper_sum_6",
        "actualprice_rel_plan_oper_sum_6",
    ],
    "Макропоказатели": [
        "ind_83_1_2_mean_6_rel_prev_1", "ind_66_1_2_median_12_rel_prev_6",
    ],
}


def build_project_rp_causal_links() -> CausalLinks:
    """
    Causal graph project_rp (эскроу / проектное финансирование).

    1. Остатки эскроу: temporal prev → mean.
    2. Поступления/продажи → покрытие plan_oper.
    3. Недостаток эскроу → insufficient_dog_cnt.
    4. Макро → ликвидность проекта / поступления.
    """
    links = CausalLinks()

    # --- 1. Temporal остатки ---
    links.add_causes_effects("paidmoney_rel_prev_1", [
        "paidmoney_rel_mean_3", "paidmoney_rel_mean_6", "paidmoney_rel_prev_3",
    ])
    links.add_causes_effects(
        ["paidmoney_rel_mean_6", "paidmoney_rel_prev_3"],
        "paidmoney_rel_ssud_zad_rub",
    )

    # --- 2. Факт vs план, покрытие погашений ---
    links.add_causes_effects("escrow_fact_dev_plan", [
        "sum_deposit_escrow_rel_plan_oper_sum_3", "insufficient_dog_cnt_3",
    ])
    links.add_causes_effects(
        "sum_deposit_escrow_rel_plan_oper_sum_3",
        "sum_deposit_escrow_rel_plan_oper_sum_6",
    )
    links.add_causes_effects(
        ["actualprice_rel_plan_oper_sum_6", "escrow_fact_dev_plan"],
        ["sum_deposit_escrow_rel_plan_oper_sum_6", "paidmoney_rel_mean_3"],
    )
    links.add_causes_effects("insufficient_dog_cnt_3", "paidmoney_rel_ssud_zad_rub")

    # --- 3. Макро → эскроу stress ---
    links.add_causes_effects("ind_83_1_2_mean_6_rel_prev_1", [
        "escrow_fact_dev_plan", "paidmoney_rel_mean_6",
    ])
    links.add_causes_effects("ind_66_1_2_median_12_rel_prev_6", [
        "actualprice_rel_plan_oper_sum_6", "sum_deposit_escrow_rel_plan_oper_sum_6",
    ])

    return links


def build_project_rp_cross_module_links() -> CausalLinks:
    """Связи project_rp ↔ finance / credit_history / meta / ФЖН.

    Returns:
        CausalLinks: ссуда/plan_oper/выручка/ФЖН → эскроу и покрытие.
    """
    links = CausalLinks()
    links.add_causes_effects(
        ["ssud_zad_rub_rel_exposure", "ssud_zad_rub_rel_mean_6"],
        "paidmoney_rel_ssud_zad_rub",
    )
    links.add_causes_effects(
        ["plan_oper_sum_6_rel_asset", "base3_plan_oper_6", "plan_oper_sum_6_rel_revenue_cur_sum_6"],
        [
            "sum_deposit_escrow_rel_plan_oper_sum_3",
            "sum_deposit_escrow_rel_plan_oper_sum_6",
            "actualprice_rel_plan_oper_sum_6",
        ],
    )
    links.add_causes_effects(
        ["proceeds_by_q_ltm_rel_prev_q_4", "dynamic_oborot_act"],
        ["actualprice_rel_plan_oper_sum_6", "escrow_fact_dev_plan"],
    )
    links.add_causes_effects("is_fzn_risk_segm", [
        "paidmoney_rel_ssud_zad_rub", "escrow_fact_dev_plan", "insufficient_dog_cnt_3",
    ])
    links.add_causes_effects("tip_kr_4_max_12", [
        "paidmoney_rel_mean_6", "sum_deposit_escrow_rel_plan_oper_sum_6",
    ])
    # meta horizon preds — см. build_meta_cross_module_links (score -> pred)
    return links


def build_project_rp_spec(
    n_estimators: int = 80,
    max_depth: int = 3,
    random_state: int = 707,
) -> BaseModelSpec:
    """Спецификация XGB первого уровня для домена «project_rp».

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_project_rp``,
        ``features=PROJECT_RP_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_project_rp",
        domain="project_rp",
        features=list(PROJECT_RP_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.06,
            subsample=0.9,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def project_rp_catalog_dataframe():
    """Таблица каталога project_rp для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in PROJECT_RP_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in PROJECT_RP_CLUSTERS.items() if name in fs),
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
