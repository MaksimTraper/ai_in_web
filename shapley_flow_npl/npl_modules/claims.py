"""
Модуль №2 — Иски / судебная активность (claims, ПРАВО.ру).

Каталог признаков, семантические кластеры и causal graph для Shapley Flow.
"""
from typing import Dict, List, Optional

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

# ---------------------------------------------------------------------------
# Каталог (группа -> {имя: описание})
# ---------------------------------------------------------------------------

CLAIMS_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {
        "inn": "ИНН",
        "date": "Дата",
    },
    "Иски": {
        "base1_otv": "Иски к заемщику (активные, 12 мес.) / чистые активы (ПРАВО.ру)",
        "base1_otv_rel_industry_mean": "base1_otv — отношение к среднему по отрасли",
        "base2_ist": "Иски заемщика (истец, 12 мес.) / дебиторская задолженность",
        "c_claim_sum_rel_mean_12": "Сумма исковых требований к заемщику / среднее за 12 мес.",
        "c_claim_sum_rel_mean_3": "Сумма исковых требований к заемщику / среднее за 3 мес.",
        "c_claim_sum_rel_mean_6": "Сумма исковых требований к заемщику / среднее за 6 мес.",
        "c_claim_sum_rel_median_12": "Сумма исковых требований к заемщику / медиана за 12 мес.",
        "c_claim_sum_rel_median_3": "Сумма исковых требований к заемщику / медиана за 3 мес.",
        "c_claim_sum_rel_median_6": "Сумма исковых требований к заемщику / медиана за 6 мес.",
        "c_claim_sum_rel_prev_1": "Сумма исковых требований к заемщику / пред. месяц",
        "c_claim_sum_rel_prev_12": "Сумма исковых требований к заемщику / 12 мес. назад",
        "count_isk_prev_year": "Кол-во исков за последние 12 месяцев",
        "dynamic_ist": "Сумма активных исков (истец) / АППГ",
        "dynamic_otv": "Сумма активных исков (ответчик) / АППГ",
        "dynamic_otv_all": "Сумма всех исков (ответчик) / АППГ",
        "pravo_judge_1_1_max_12": "Суд: истец/кредитор, банкротство организаций — max 12 мес.",
        "pravo_judge_1_1_max_3": "Суд: истец/кредитор, банкротство организаций — max 3 мес.",
        "pravo_judge_1_1_max_6": "Суд: истец/кредитор, банкротство организаций — max 6 мес.",
        "pravo_judge_1_2_max_12": "Суд: истец/кредитор, гражд. эконом. споры — max 12 мес.",
        "pravo_judge_1_4_max_6": "Суд: истец/кредитор, админ. эконом. споры — max 6 мес.",
        "pravo_judge_1_5_max_12": "Суд: истец/кредитор, банкротство граждан — max 12 мес.",
        "pravo_judge_1_5_max_6": "Суд: истец/кредитор, банкротство граждан — max 6 мес.",
        "pravo_judge_1_max_3": "Суд: истец/кредитор (все типы) — max 3 мес.",
        "pravo_judge_2_1_max_12": "Суд: ответчик, банкротство организаций — max 12 мес.",
        "pravo_judge_2_1_max_3": "Суд: ответчик, банкротство организаций — max 3 мес.",
        "pravo_judge_2_1_max_6": "Суд: ответчик, банкротство организаций — max 6 мес.",
        "pravo_judge_2_2_max_3": "Суд: ответчик, гражд. эконом. споры — max 3 мес.",
        "pravo_judge_2_3_max_12": "Суд: ответчик, оспаривание решений трет. судов — max 12 мес.",
        "pravo_judge_2_4_max_6": "Суд: ответчик, админ. эконом. споры — max 6 мес.",
        "pravo_judge_2_max_3": "Суд: ответчик (все типы) — max 3 мес.",
    },
    "Взыскания": {
        "c_claim_to_pay_rel_mean_12": "Присуждённые взыскания / среднее за 12 мес.",
        "c_claim_to_pay_rel_mean_3": "Присуждённые взыскания / среднее за 3 мес.",
        "c_claim_to_pay_rel_mean_6": "Присуждённые взыскания / среднее за 6 мес.",
        "c_claim_to_pay_rel_median_12": "Присуждённые взыскания / медиана за 12 мес.",
        "c_claim_to_pay_rel_median_3": "Присуждённые взыскания / медиана за 3 мес.",
        "c_claim_to_pay_rel_median_6": "Присуждённые взыскания / медиана за 6 мес.",
        "c_claim_to_pay_rel_prev_1": "Присуждённые взыскания / пред. месяц",
        "c_claim_to_pay_rel_prev_12": "Присуждённые взыскания / 12 мес. назад",
    },
    "Другое": {
        "pravo_judge_1_5_max_3": "Суд: истец/кредитор, банкротство граждан — max 3 мес.",
    },
    "Риск сегменты": {
        "is_fzn_risk_segm": "Сегмент ФЖН (финансирование жилой недвижимости)",
    },
}

METADATA_FEATURES = {"inn", "date"}

CLAIMS_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in CLAIMS_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

# Семантические кластеры
CLAIMS_CLUSTERS: Dict[str, List[str]] = {
    "Иски как ответчик (риск взыскания)": [
        "base1_otv", "base1_otv_rel_industry_mean",
        "dynamic_otv", "dynamic_otv_all",
        "c_claim_sum_rel_mean_3", "c_claim_sum_rel_mean_6", "c_claim_sum_rel_mean_12",
        "c_claim_sum_rel_median_3", "c_claim_sum_rel_median_6", "c_claim_sum_rel_median_12",
        "c_claim_sum_rel_prev_1", "c_claim_sum_rel_prev_12",
        "count_isk_prev_year",
        "pravo_judge_2_max_3", "pravo_judge_2_1_max_3", "pravo_judge_2_1_max_6",
        "pravo_judge_2_1_max_12", "pravo_judge_2_2_max_3", "pravo_judge_2_3_max_12",
        "pravo_judge_2_4_max_6",
    ],
    "Иски как истец (активная судебная позиция)": [
        "base2_ist", "dynamic_ist",
        "pravo_judge_1_max_3", "pravo_judge_1_1_max_3", "pravo_judge_1_1_max_6",
        "pravo_judge_1_1_max_12", "pravo_judge_1_2_max_12", "pravo_judge_1_4_max_6",
        "pravo_judge_1_5_max_3", "pravo_judge_1_5_max_6", "pravo_judge_1_5_max_12",
    ],
    "Банкротство (суд)": [
        "pravo_judge_1_1_max_12", "pravo_judge_1_1_max_3", "pravo_judge_1_1_max_6",
        "pravo_judge_2_1_max_12", "pravo_judge_2_1_max_3", "pravo_judge_2_1_max_6",
        "pravo_judge_1_5_max_12", "pravo_judge_1_5_max_6", "pravo_judge_1_5_max_3",
    ],
    "Присуждённые взыскания": [
        "c_claim_to_pay_rel_mean_3", "c_claim_to_pay_rel_mean_6", "c_claim_to_pay_rel_mean_12",
        "c_claim_to_pay_rel_median_3", "c_claim_to_pay_rel_median_6", "c_claim_to_pay_rel_median_12",
        "c_claim_to_pay_rel_prev_1", "c_claim_to_pay_rel_prev_12",
    ],
    "Риск-сегменты": [
        "is_fzn_risk_segm",
    ],
}

# Признаки, общие с модулем finance (для cross-module graph в §5)
CLAIMS_SHARED_WITH_FINANCE = {"is_fzn_risk_segm"}


def build_claims_causal_links() -> CausalLinks:
    """
    Causal graph модуля «Иски / выдачи».

    Принципы:
      1. count_isk → базовые метрики ответчика (base1_otv) и динамики.
      2. c_claim_sum: prev_1 → mean/median (3/6/12) — временная структура.
      3. pravo_judge_2_* (ответчик) → base1_otv, c_claim_sum (иски К заемщику).
      4. pravo_judge_1_* (истец) → base2_ist, dynamic_ist.
      5. Банкротство (1_1, 2_1, 1_5) → dynamic_otv / dynamic_ist.
      6. Иски → взыскания: c_claim_sum → c_claim_to_pay (иск → присуждение).
      7. base1_otv → base1_otv_rel_industry_mean.
      8. is_fzn_risk_segm → судебная активность (ФЖН).
    """
    links = CausalLinks()

    # --- 1. Объём исков ---
    links.add_causes_effects("count_isk_prev_year", [
        "base1_otv", "dynamic_otv", "dynamic_otv_all", "dynamic_ist",
        "c_claim_sum_rel_prev_1",
    ])
    links.add_causes_effects("base1_otv", "base1_otv_rel_industry_mean")

    # --- 2. Временная структура суммы исков К заемщику ---
    links.add_causes_effects("c_claim_sum_rel_prev_1", [
        "c_claim_sum_rel_mean_3", "c_claim_sum_rel_mean_6", "c_claim_sum_rel_mean_12",
        "c_claim_sum_rel_median_3", "c_claim_sum_rel_median_6", "c_claim_sum_rel_median_12",
        "c_claim_sum_rel_prev_12",
    ])
    links.add_causes_effects(
        ["c_claim_sum_rel_mean_12", "c_claim_sum_rel_median_12"],
        ["dynamic_otv", "dynamic_otv_all"],
    )

    # --- 3. Ответчик: суд → метрики ответчика ---
    defendant_courts = [
        "pravo_judge_2_max_3", "pravo_judge_2_1_max_3", "pravo_judge_2_1_max_6",
        "pravo_judge_2_1_max_12", "pravo_judge_2_2_max_3", "pravo_judge_2_3_max_12",
        "pravo_judge_2_4_max_6",
    ]
    links.add_causes_effects(defendant_courts, [
        "base1_otv", "c_claim_sum_rel_prev_1", "dynamic_otv",
    ])
    links.add_causes_effects(
        ["pravo_judge_2_1_max_12", "pravo_judge_2_1_max_6", "pravo_judge_2_1_max_3"],
        "dynamic_otv_all",
    )

    # --- 4. Истец: суд → метрики истца ---
    plaintiff_courts = [
        "pravo_judge_1_max_3", "pravo_judge_1_1_max_3", "pravo_judge_1_1_max_6",
        "pravo_judge_1_1_max_12", "pravo_judge_1_2_max_12", "pravo_judge_1_4_max_6",
        "pravo_judge_1_5_max_3", "pravo_judge_1_5_max_6", "pravo_judge_1_5_max_12",
    ]
    links.add_causes_effects(plaintiff_courts, ["base2_ist", "dynamic_ist"])

    # --- 5. Иски → присуждённые взыскания ---
    links.add_causes_effects(
        ["c_claim_sum_rel_prev_1", "c_claim_sum_rel_mean_12", "base1_otv"],
        "c_claim_to_pay_rel_prev_1",
    )
    links.add_causes_effects("c_claim_to_pay_rel_prev_1", [
        "c_claim_to_pay_rel_mean_3", "c_claim_to_pay_rel_mean_6", "c_claim_to_pay_rel_mean_12",
        "c_claim_to_pay_rel_median_3", "c_claim_to_pay_rel_median_6", "c_claim_to_pay_rel_median_12",
        "c_claim_to_pay_rel_prev_12",
    ])

    # --- 6. YoY динамики ---
    links.add_causes_effects("dynamic_otv", "dynamic_otv_all")
    links.add_causes_effects("c_claim_sum_rel_prev_12", ["dynamic_otv", "dynamic_ist"])

    # --- 7. Сегмент ФЖН ---
    links.add_causes_effects("is_fzn_risk_segm", [
        "base1_otv", "pravo_judge_2_1_max_12", "count_isk_prev_year",
    ])

    return links


def build_claims_cross_module_links() -> CausalLinks:
    """
    Рёбра claims ↔ finance (добавлять при сборке полного графа в §5).

    base1_otv и base2_ist уже содержат нормировку на активы/дебиторку,
    но явные связи с finance-якорями улучшают интерпретацию SF.
    """
    links = CausalLinks()
    links.add_causes_effects(
        ["other_fund_to_asset_qty_curr_year", "debt_due_to_debt_qty_curr_year"],
        ["base1_otv", "base2_ist"],
    )
    links.add_causes_effects("debt_on_assets", ["base1_otv", "c_claim_sum_rel_mean_12"])
    return links


def build_claims_spec(
    n_estimators: int = 100,
    max_depth: int = 4,
    random_state: int = 202,
) -> BaseModelSpec:
    """Спецификация XGB первого уровня для домена «claims».

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_claims``,
        ``features=CLAIMS_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_claims",
        domain="claims",
        features=list(CLAIMS_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.85,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def claims_catalog_dataframe():
    """Таблица каталога claims для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in CLAIMS_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in CLAIMS_CLUSTERS.items() if name in fs),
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
