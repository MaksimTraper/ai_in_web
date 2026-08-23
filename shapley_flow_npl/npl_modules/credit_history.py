"""
Модуль №3 — Кредитная история (credit_history, АС ЕКС / Сбер).

Каталог признаков, семантические кластеры и causal graph для Shapley Flow.
"""
from typing import Dict, List, Optional

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

CREDIT_HISTORY_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {
        "inn": "ИНН",
        "date": "Дата",
    },
    "Долговая нагрузка": {
        "base3_plan_oper_6": "Плановые погашения Сбер 6 мес. / оборотные активы",
        "plan_oper_sum_6_rel_revenue_cur_sum_6": "Плановые погашения 6 мес. / выручка 6 мес. (ЕКС+1С)",
        "base3_plan_oper_prev_3": "base3_plan_oper_6 — значение 3 мес. назад",
        "ssud_zad_rub_rel_appg_sum_1": "Ссудная задолженность / сумма 1 мес. АППГ",
        "ssud_zad_rub_rel_appg_sum_3": "Ссудная задолженность / сумма 3 мес. АППГ",
        "ssud_zad_rub_rel_mean_12": "Ссудная задолженность / среднее 12 мес.",
        "ssud_zad_rub_rel_mean_6": "Ссудная задолженность / среднее 6 мес.",
        "ssud_zad_rub_rel_median_12": "Ссудная задолженность / медиана 12 мес.",
        "sum_dog_val_rel_appg_sum_1": "Заключённые договоры / сумма 1 мес. АППГ",
        "sum_dog_val_rel_appg_sum_3": "Заключённые договоры / сумма 3 мес. АППГ",
        "sum_dog_val_rel_mean_12": "Заключённые договоры / среднее 12 мес.",
        "sum_dog_val_rel_mean_3": "Заключённые договоры / среднее 3 мес.",
        "sum_dog_val_rel_mean_6": "Заключённые договоры / среднее 6 мес.",
        "sum_dog_val_rel_median_12": "Заключённые договоры / медиана 12 мес.",
        "sum_dog_val_rel_median_6": "Заключённые договоры / медиана 6 мес.",
        "sum_dog_val_rel_prev_1": "Заключённые договоры / пред. месяц",
        "sum_vyd_val_rel_appg_sum_3": "Выданные кредиты / сумма 3 мес. АППГ",
        "sum_vyd_val_rel_mean_3": "Выданные кредиты / среднее 3 мес.",
        "sum_vyd_val_rel_prev_1": "Выданные кредиты / пред. месяц",
        "tip_kr_1_max_12": "Корпоративное кредитование / КИ — max 12 мес.",
        "tip_kr_1_max_3": "Корпоративное кредитование / КИ — max 3 мес.",
        "tip_kr_1_max_6": "Корпоративное кредитование / КИ — max 6 мес.",
        "tip_kr_2_max_12": "Инвестиционное кредитование — max 12 мес.",
        "tip_kr_2_max_3": "Инвестиционное кредитование — max 3 мес.",
        "tip_kr_2_max_6": "Инвестиционное кредитование — max 6 мес.",
        "tip_kr_3_max_12": "Овердрафт — max 12 мес.",
        "tip_kr_3_max_3": "Овердрафт — max 3 мес.",
        "tip_kr_3_max_6": "Овердрафт — max 6 мес.",
        "tip_kr_4_max_12": "Проектное финансирование — max 12 мес.",
        "tip_kr_4_max_3": "Проектное финансирование — max 3 мес.",
        "tip_kr_4_max_6": "Проектное финансирование — max 6 мес.",
        "tip_kr_other_max_12": "Тип кредитования «Другое» — max 12 мес.",
        "tip_kr_other_max_3": "Тип кредитования «Другое» — max 3 мес.",
        "tip_kr_other_max_6": "Тип кредитования «Другое» — max 6 мес.",
        "exposure_rel_prev_1": "Exposure / пред. месяц",
        "exposure_rel_prev_3": "Exposure / 3 мес. назад",
        "exposure_rel_prev_6": "Exposure / 6 мес. назад",
        "exposure_rel_prev_12": "Exposure / 12 мес. назад",
        "grntee_rub_rel_prev_6": "Выданные гарантии/поручительства / 6 мес. назад",
        "grntee_rub_rel_revenue_cur": "Гарантии/поручительства / выручка (ЕКС+1С)",
        "sbl_overdebt_currentsum_rel_exposure": "Просрочка СберЛизинг / exposure",
        "ssud_zad_rub_rel_exposure": "Ссудная задолженность / exposure",
        "unused_limit_rub_rel_prev_1": "Неиспользованный лимит / пред. значение",
        "unused_limit_rub_rel_prev_3": "Неиспользованный лимит / 3 мес. назад",
        "unused_limit_rub_rel_revenue_cur": "Неиспользованный лимит / выручка",
        "unused_limit_rub_rel_exposure": "Неиспользованный лимит / exposure",
    },
    "Залоги": {
        "plan_oper_sum_3_rel_agr_collat_rub_amt_rel_mean_3": "Погашения 3 мес. / обеспечение — / среднее 3 мес.",
        "plan_oper_sum_3_rel_agr_collat_rub_amt_rel_mean_6": "Погашения 3 мес. / обеспечение — / среднее 6 мес.",
    },
    "Выручка": {
        "base_planop_crflow": "Плановые погашения 3 мес. / выручка 3 мес.",
    },
    "Просрочка": {
        "cnt_fact_oper": "Случаи выноса на просрочку за 6 мес.",
        "sbl_cnt_fact_oper": "Просрочки СберЛизинг за 6 мес.",
        "days_of_delay_sum_sum_6": "Дней в просрочке за 6 мес.",
        "max_max_days": "Макс. дней просрочки у компании-поручителя",
    },
    "Другое": {
        "credit_history_quality": "Качество кредитной истории за 3 года",
    },
    "Рейтинг": {
        "kr_rating_25_max_12": "Рейтинг 25 — max 12 мес.",
        "kr_rating_25_max_3": "Рейтинг 25 — max 3 мес.",
        "kr_rating_25_max_6": "Рейтинг 25 — max 6 мес.",
        "kr_rating_26_max_12": "Рейтинг 26 — max 12 мес.",
        "kr_rating_26_max_3": "Рейтинг 26 — max 3 мес.",
        "kr_rating_26_max_6": "Рейтинг 26 — max 6 мес.",
    },
    "Реструктуризация": {
        "restr_max_12": "Реструктуризация — max 12 мес.",
        "restr_max_3": "Реструктуризация — max 3 мес.",
        "restr_max_6": "Реструктуризация — max 6 мес.",
        "restr_prev_1": "Реструктуризация — пред. месяц",
    },
    "Риск сегменты": {
        "is_fzn_risk_segm": "Сегмент ФЖН",
    },
    "Этап резервирования": {
        "stage_code_1": "Этап резервирования I — текущее",
        "stage_code_1_sum_3": "Этап I — случаев за 3 мес.",
        "stage_code_1_sum_6": "Этап I — случаев за 6 мес.",
    },
    "Качество ссуды": {
        "qlty_code_1": "Категория качества I — текущее",
        "qlty_code_1_mean_6": "Категория I — доля за 6 мес.",
        "qlty_code_1_sum_3": "Категория I — случаев за 3 мес.",
        "qlty_code_1_sum_6": "Категория I — случаев за 6 мес.",
    },
    "Несовместные клиенты": {
        "is_disjoint_grntee": "Несовместный клиент (гарантии)",
        "is_disjoint_sbl": "Несовместный клиент (СберЛизинг)",
    },
    "Резерв": {
        "loss_allow_debt_rub_rel_prev_1": "Резерв срочная+просроч. / пред. мес.",
        "loss_allow_debt_rub_rel_prev_3": "Резерв срочная+просроч. / 3 мес.",
        "loss_allow_debt_rub_rel_prev_6": "Резерв срочная+просроч. / 6 мес.",
        "loss_allow_grntee_rub_rel_prev_6": "Резерв по гарантиям / 6 мес.",
        "loss_allow_grntee_rub_rel_prev_12": "Резерв по гарантиям / 12 мес.",
        "loss_allowance_bal_rub_rel_prev_1": "Резерв балансовый / пред. мес.",
        "loss_allowance_bal_rub_rel_prev_3": "Резерв балансовый / 3 мес.",
        "loss_allowance_bal_rub_rel_prev_6": "Резерв балансовый / 6 мес.",
        "loss_allowance_off_rate_max_rel_prev_6": "Max ставка резерва внебаланс / 6 мес.",
        "loss_allowance_off_rub_rel_prev_1": "Резерв внебаланс / пред. значение",
        "loss_allowance_off_rub_rel_prev_6": "Резерв внебаланс / 6 мес.",
        "loss_allowance_off_rub_rel_prev_12": "Резерв внебаланс / 12 мес.",
        "prvsn_debt_rub_rel_prev_1": "РВПС / пред. месяц",
        "prvsn_debt_rub_rel_prev_3": "РВПС / 3 мес.",
        "prvsn_debt_rub_rel_prev_6": "РВПС / 6 мес.",
        "prvsn_debt_rub_rel_prev_12": "РВПС / 12 мес.",
        "prvsn_rate_median": "Ставка резервирования — медиана",
        "prvsn_rate_min": "Ставка резервирования — минимум",
        "prvsn_rate_max_rel_prev_3": "Max ставка резервирования / 3 мес.",
        "prvsn_rate_max_rel_prev_6": "Max ставка резервирования / 6 мес.",
        "prvsn_rate_min_rel_prev_6": "Min ставка резервирования / 6 мес.",
        "prvsn_rate_min_rel_prev_12": "Min ставка резервирования / 12 мес.",
    },
    "Зона по клиенту": {
        "is_green_zone_sbl": "Зелёная зона СберЛизинг",
        "sbl_zone": "Зона по клиенту СберЛизинг",
    },
}

METADATA_FEATURES = {"inn", "date"}

CREDIT_HISTORY_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in CREDIT_HISTORY_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

CREDIT_HISTORY_CLUSTERS: Dict[str, List[str]] = {
    "Exposure и ссудная задолженность": [
        "exposure_rel_prev_1", "exposure_rel_prev_3", "exposure_rel_prev_6", "exposure_rel_prev_12",
        "ssud_zad_rub_rel_appg_sum_1", "ssud_zad_rub_rel_appg_sum_3",
        "ssud_zad_rub_rel_mean_6", "ssud_zad_rub_rel_mean_12", "ssud_zad_rub_rel_median_12",
        "ssud_zad_rub_rel_exposure",
    ],
    "Новые договоры и выдачи": [
        "sum_dog_val_rel_prev_1", "sum_dog_val_rel_mean_3", "sum_dog_val_rel_mean_6",
        "sum_dog_val_rel_mean_12", "sum_dog_val_rel_median_6", "sum_dog_val_rel_median_12",
        "sum_dog_val_rel_appg_sum_1", "sum_dog_val_rel_appg_sum_3",
        "sum_vyd_val_rel_prev_1", "sum_vyd_val_rel_mean_3", "sum_vyd_val_rel_appg_sum_3",
    ],
    "Debt service (плановые погашения)": [
        "base3_plan_oper_6", "base3_plan_oper_prev_3",
        "plan_oper_sum_6_rel_revenue_cur_sum_6", "base_planop_crflow",
        "plan_oper_sum_3_rel_agr_collat_rub_amt_rel_mean_3",
        "plan_oper_sum_3_rel_agr_collat_rub_amt_rel_mean_6",
    ],
    "Типы кредитования": [
        "tip_kr_1_max_3", "tip_kr_1_max_6", "tip_kr_1_max_12",
        "tip_kr_2_max_3", "tip_kr_2_max_6", "tip_kr_2_max_12",
        "tip_kr_3_max_3", "tip_kr_3_max_6", "tip_kr_3_max_12",
        "tip_kr_4_max_3", "tip_kr_4_max_6", "tip_kr_4_max_12",
        "tip_kr_other_max_3", "tip_kr_other_max_6", "tip_kr_other_max_12",
    ],
    "Гарантии и лимиты": [
        "grntee_rub_rel_prev_6", "grntee_rub_rel_revenue_cur",
        "unused_limit_rub_rel_prev_1", "unused_limit_rub_rel_prev_3",
        "unused_limit_rub_rel_revenue_cur", "unused_limit_rub_rel_exposure",
    ],
    "Просрочка (прямой сигнал)": [
        "cnt_fact_oper", "sbl_cnt_fact_oper", "days_of_delay_sum_sum_6",
        "max_max_days", "sbl_overdebt_currentsum_rel_exposure",
    ],
    "Резервирование IFRS": [
        "stage_code_1", "stage_code_1_sum_3", "stage_code_1_sum_6",
        "qlty_code_1", "qlty_code_1_mean_6", "qlty_code_1_sum_3", "qlty_code_1_sum_6",
        "prvsn_rate_median", "prvsn_rate_min",
        "prvsn_rate_max_rel_prev_3", "prvsn_rate_max_rel_prev_6",
        "prvsn_rate_min_rel_prev_6", "prvsn_rate_min_rel_prev_12",
    ],
    "Оценочные резервы": [
        "loss_allow_debt_rub_rel_prev_1", "loss_allow_debt_rub_rel_prev_3",
        "loss_allow_debt_rub_rel_prev_6", "loss_allow_grntee_rub_rel_prev_6",
        "loss_allow_grntee_rub_rel_prev_12", "loss_allowance_bal_rub_rel_prev_1",
        "loss_allowance_bal_rub_rel_prev_3", "loss_allowance_bal_rub_rel_prev_6",
        "loss_allowance_off_rate_max_rel_prev_6", "loss_allowance_off_rub_rel_prev_1",
        "loss_allowance_off_rub_rel_prev_6", "loss_allowance_off_rub_rel_prev_12",
        "prvsn_debt_rub_rel_prev_1", "prvsn_debt_rub_rel_prev_3",
        "prvsn_debt_rub_rel_prev_6", "prvsn_debt_rub_rel_prev_12",
    ],
    "Реструктуризация и рейтинг": [
        "restr_max_3", "restr_max_6", "restr_max_12", "restr_prev_1",
        "kr_rating_25_max_3", "kr_rating_25_max_6", "kr_rating_25_max_12",
        "kr_rating_26_max_3", "kr_rating_26_max_6", "kr_rating_26_max_12",
        "credit_history_quality",
    ],
    "СберЛизинг и зона": [
        "is_disjoint_sbl", "is_disjoint_grntee",
        "is_green_zone_sbl", "sbl_zone", "sbl_cnt_fact_oper",
    ],
    "Риск-сегменты": [
        "is_fzn_risk_segm",
    ],
}

CREDIT_HISTORY_SHARED_FEATURES = {"is_fzn_risk_segm"}

# Типы кредитования: у каждого в источнике есть окна max_3 / max_6 / max_12
TIP_KR_TYPES = ("tip_kr_1", "tip_kr_2", "tip_kr_3", "tip_kr_4", "tip_kr_other")

# Внутренние рейтинги: окна max_3 / max_6 / max_12
KR_RATING_CODES = ("kr_rating_25", "kr_rating_26")


def build_credit_history_causal_links() -> CausalLinks:
    """
    Causal graph модуля «Кредитная история».

    Цепочки:
      выдачи/договоры → ссудная задолженность → exposure
      debt service → покрытие выручкой
      просрочка → стадия/качество → резервы
      реструктуризация/рейтинг → качество КИ
    """
    links = CausalLinks()

    # --- 1. Новые договоры → баланс ---
    links.add_causes_effects("sum_dog_val_rel_prev_1", [
        "sum_dog_val_rel_mean_3", "sum_dog_val_rel_mean_6", "sum_dog_val_rel_mean_12",
        "sum_dog_val_rel_median_6", "sum_dog_val_rel_median_12",
        "sum_dog_val_rel_appg_sum_1", "sum_dog_val_rel_appg_sum_3",
    ])
    links.add_causes_effects("sum_vyd_val_rel_prev_1", [
        "sum_vyd_val_rel_mean_3", "sum_vyd_val_rel_appg_sum_3",
    ])
    links.add_causes_effects(
        ["sum_vyd_val_rel_prev_1", "sum_vyd_val_rel_mean_3"],
        ["ssud_zad_rub_rel_mean_6", "ssud_zad_rub_rel_mean_12",
         "ssud_zad_rub_rel_median_12", "ssud_zad_rub_rel_exposure"],
    )
    links.add_causes_effects(
        ["sum_dog_val_rel_mean_12", "ssud_zad_rub_rel_mean_12"],
        ["ssud_zad_rub_rel_appg_sum_1", "ssud_zad_rub_rel_appg_sum_3"],
    )

    # --- 2. Exposure dynamics ---
    links.add_causes_effects("exposure_rel_prev_1", [
        "exposure_rel_prev_3", "exposure_rel_prev_6", "exposure_rel_prev_12",
        "ssud_zad_rub_rel_exposure", "unused_limit_rub_rel_exposure",
    ])

    # --- 3. Типы кредитования: temporal → структура портфеля → договоры/exposure ---
    for tip in TIP_KR_TYPES:
        links.add_causes_effects(f"{tip}_max_3", [f"{tip}_max_6", f"{tip}_max_12"])
    links.add_causes_effects(
        [f"{tip}_max_12" for tip in TIP_KR_TYPES],
        ["sum_dog_val_rel_prev_1", "exposure_rel_prev_1"],
    )

    # --- 4. Debt service ---
    links.add_causes_effects("base3_plan_oper_prev_3", "base3_plan_oper_6")
    links.add_causes_effects("base3_plan_oper_6", [
        "plan_oper_sum_6_rel_revenue_cur_sum_6", "base_planop_crflow",
    ])
    links.add_causes_effects(
        ["plan_oper_sum_3_rel_agr_collat_rub_amt_rel_mean_3",
         "plan_oper_sum_3_rel_agr_collat_rub_amt_rel_mean_6"],
        "base_planop_crflow",
    )

    # --- 5. Просрочка → стадия/качество/резервы (ключ к NPL) ---
    links.add_causes_effects(
        ["cnt_fact_oper", "days_of_delay_sum_sum_6", "sbl_cnt_fact_oper"],
        ["stage_code_1", "stage_code_1_sum_3", "stage_code_1_sum_6",
         "qlty_code_1", "qlty_code_1_sum_3", "qlty_code_1_sum_6"],
    )
    links.add_causes_effects("sbl_overdebt_currentsum_rel_exposure", [
        "sbl_cnt_fact_oper", "days_of_delay_sum_sum_6",
    ])
    links.add_causes_effects(
        ["stage_code_1_sum_6", "qlty_code_1_mean_6"],
        ["prvsn_rate_median", "prvsn_rate_min",
         "prvsn_rate_max_rel_prev_3", "prvsn_rate_max_rel_prev_6"],
    )
    links.add_causes_effects("prvsn_rate_min", [
        "prvsn_rate_min_rel_prev_6", "prvsn_rate_min_rel_prev_12",
    ])
    links.add_causes_effects("prvsn_rate_median", [
        "loss_allow_debt_rub_rel_prev_1", "loss_allowance_bal_rub_rel_prev_1",
        "prvsn_debt_rub_rel_prev_1",
    ])
    links.add_causes_effects("prvsn_rate_max_rel_prev_6", [
        "loss_allow_debt_rub_rel_prev_6", "loss_allowance_off_rub_rel_prev_6",
        "loss_allowance_off_rate_max_rel_prev_6", "prvsn_debt_rub_rel_prev_6",
    ])

    # --- 5a. Резервы: temporal (текущий уровень тянет лаги) ---
    links.add_causes_effects("prvsn_debt_rub_rel_prev_1", [
        "prvsn_debt_rub_rel_prev_3", "prvsn_debt_rub_rel_prev_6", "prvsn_debt_rub_rel_prev_12",
    ])
    links.add_causes_effects("loss_allow_debt_rub_rel_prev_1", [
        "loss_allow_debt_rub_rel_prev_3",
    ])
    links.add_causes_effects("loss_allowance_bal_rub_rel_prev_1", [
        "loss_allowance_bal_rub_rel_prev_3", "loss_allowance_bal_rub_rel_prev_6",
    ])
    links.add_causes_effects("loss_allowance_off_rate_max_rel_prev_6", [
        "loss_allowance_off_rub_rel_prev_1",
    ])
    links.add_causes_effects("loss_allowance_off_rub_rel_prev_1", [
        "loss_allowance_off_rub_rel_prev_12",
    ])

    # --- 6. Реструктуризация / рейтинг → качество КИ ---
    links.add_causes_effects("restr_prev_1", "restr_max_3")
    links.add_causes_effects("restr_max_3", "restr_max_6")
    links.add_causes_effects("restr_max_6", "restr_max_12")
    links.add_causes_effects("restr_max_12", "credit_history_quality")
    for code in KR_RATING_CODES:
        links.add_causes_effects(f"{code}_max_3", f"{code}_max_6")
        links.add_causes_effects(f"{code}_max_6", f"{code}_max_12")
    links.add_causes_effects(
        [f"{code}_max_12" for code in KR_RATING_CODES],
        ["credit_history_quality", "qlty_code_1"],
    )

    # --- 7. Гарантии / лимиты ---
    links.add_causes_effects("grntee_rub_rel_revenue_cur", "grntee_rub_rel_prev_6")
    links.add_causes_effects(
        ["grntee_rub_rel_prev_6", "prvsn_rate_median"],
        "loss_allow_grntee_rub_rel_prev_6",
    )
    links.add_causes_effects(
        "loss_allow_grntee_rub_rel_prev_6",
        "loss_allow_grntee_rub_rel_prev_12",
    )
    links.add_causes_effects("unused_limit_rub_rel_prev_1", [
        "unused_limit_rub_rel_prev_3", "unused_limit_rub_rel_revenue_cur",
    ])

    # --- 8. Лизинг ---
    links.add_causes_effects(
        ["is_disjoint_sbl", "sbl_zone"],
        ["sbl_cnt_fact_oper", "is_green_zone_sbl", "sbl_overdebt_currentsum_rel_exposure"],
    )

    # --- 8a. Поручители и несовместные клиенты по гарантиям ---
    links.add_causes_effects("is_disjoint_grntee", [
        "max_max_days", "grntee_rub_rel_revenue_cur",
    ])
    links.add_causes_effects("max_max_days", ["credit_history_quality", "stage_code_1"])

    # --- 9. Сегмент ФЖН ---
    links.add_causes_effects("is_fzn_risk_segm", [
        "tip_kr_4_max_12", "base3_plan_oper_6", "stage_code_1",
    ])

    return links


def build_credit_history_cross_module_links() -> CausalLinks:
    """Связи credit_history ↔ finance / claims.

    Returns:
        CausalLinks: активы/exposure/выручка → КИ; просрочка → иски.
    """
    links = CausalLinks()
    links.add_causes_effects(
        ["plan_oper_sum_6_rel_asset", "cur_asset_diff_prev_q_3"],
        ["base3_plan_oper_6", "base3_plan_oper_prev_3"],
    )
    links.add_causes_effects(
        ["exposure_rel_asset", "debt_on_assets"],
        ["exposure_rel_prev_1", "ssud_zad_rub_rel_exposure"],
    )
    links.add_causes_effects(
        "proceeds_by_q_ltm_rel_prev_q_4",
        ["plan_oper_sum_6_rel_revenue_cur_sum_6", "unused_limit_rub_rel_revenue_cur"],
    )
    links.add_causes_effects(
        ["cnt_fact_oper", "days_of_delay_sum_sum_6"],
        ["base1_otv", "dynamic_otv"],
    )
    return links


def build_credit_history_spec(
    n_estimators: int = 120,
    max_depth: int = 4,
    random_state: int = 303,
) -> BaseModelSpec:
    """Спецификация XGB первого уровня для домена «credit_history».

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_credit_history``,
        ``features=CREDIT_HISTORY_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_credit_history",
        domain="credit_history",
        features=list(CREDIT_HISTORY_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.85,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def credit_history_catalog_dataframe():
    """Таблица каталога credit_history для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in CREDIT_HISTORY_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in CREDIT_HISTORY_CLUSTERS.items() if name in fs),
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
