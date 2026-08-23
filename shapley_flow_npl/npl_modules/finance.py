"""
Модуль №1 — Финансы (NPL 5+ stacking).

Каталог признаков, семантические кластеры и causal graph для Shapley Flow.
"""
from typing import Dict, List, Optional

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

# ---------------------------------------------------------------------------
# Каталог признаков (группа -> {имя: описание})
# ---------------------------------------------------------------------------

FINANCE_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {
        "inn": "ИНН",
        "date": "Дата",
    },
    "Другое": {
        "amort_curr_year_beginning": "Амортизация - значение на начало текущего года",
        "auth_fund_curr_year": "Уставный капитал - текущее значение",
        "auth_fund_year_before_last": "Уставный капитал - значение за аналогичный период 2 года назад",
        "cash_curr_year": "Денежные средства - текущее значение",
        "cash_curr_year_beginning": "Денежные средства - значение на начало текущего года",
        "cash_last_year": "Денежные средства - значение за АППГ",
        "cash_year_before_last": "Денежные средства - значение за аналогичный период 2 года назад",
        "cost_sale_year_before_last": "Себестоимость продаж - значение за аналогичный период 2 года назад",
        "fix_asset_curr_year": "Основные средства - текущее значение",
        "fix_asset_curr_year_beginning": "Основные средства - значение на начало текущего года",
        "fix_asset_last_year": "Основные средства - значение за АППГ",
        "fix_asset_last_year_beginning": "Основные средства - значение на начало предыдущего года",
        "fix_asset_year_before_last": "Основные средства - значение за аналогичный период 2 года назад",
        "income_other_org": "Доходы от участия в других организациях",
        "inventory_curr_year": "Запасы - текущее значение",
        "inventory_curr_year_beginning": "Запасы - значение на начало текущего года",
        "inventory_year_before_last": "Запасы - значение за аналогичный период 2 года назад",
        "other_exp_year_before_last": "Прочие расходы - значение за аналогичный период 2 года назад",
        "other_income_last_year_beginning": "Прочие доходы - значение на начало предыдущего года",
        "other_income_year_before_last": "Прочие доходы - значение за аналогичный период 2 года назад",
        "other_notrnovr_asset_curr_year": "Прочие внеоборотные активы - текущее значение",
        "other_notrnovr_asset_last_year": "Прочие внеоборотные активы - значение за АППГ",
        "other_tax_curr_year": "Прочие налоги - текущее значение",
        "interest_receive_rel_prev_q_4": "Отношение процентов к получению к значению за АППГ",
        "profit_rel_prev_q_4": "Отношение чистой прибыли (убытка) к значению за АППГ",
        "profit_b_tax": "Прибыль (убыток) до налогообложения",
        "sale_profit": "Прибыль (убыток) от продаж",
        "sel_exp_curr_year": "Коммерческие расходы - текущее значение",
        "sel_exp_year_before_last": "Коммерческие расходы - значение за аналогичный период 2 года назад",
        "var01_cash_to_asset1": "Ограничения по р/с (ФНС) / чистые активы АС ФОК",
        "var54_q117a_debt_ebit": "Долговая нагрузка",
    },
    "Финансовые показатели": {
        "asset_diff_prev_q_4": "Активы - разница со значением за 4 квартала до",
        "asset_diff_prev_q_4_rel": "Активы - относительная разница за 4 квартала",
        "borrowed_fund_rel_liab": "Долгосрочные кредиты и займы / обязательства и капитал",
        "ebit": "EBIT",
        "capital_on_equity_ratio": "Коэф. обеспеченности собственными средствами",
        "cur_asset_diff_prev_q_3": "Оборотные активы - разница за 3 квартала",
        "ktl_qty_diff_prev_q_4_rel": "Коэф. текущей ликвидности - отн. разница за 4 кв.",
        "d11": "Динамика дебиторской задолженности (YoY)",
        "d19": "Динамика нераспределенной прибыли (YoY)",
        "d21": "Динамика заёмных средств долгосрочных (YoY)",
        "d24": "Динамика долгосрочных обязательств (YoY)",
        "d25": "Динамика заёмных средств краткосрочных (YoY)",
        "d26": "Динамика кредиторской задолженности (YoY)",
        "d28": "Динамика краткосрочных обязательств (YoY)",
        "d3": "Динамика доходных вложений в мат. ценности (YoY)",
        "d30": "Динамика себестоимости продаж (YoY)",
        "d32": "Динамика коммерческих расходов (YoY)",
        "d34": "Динамика прибыли от продажи (YoY)",
        "d35": "Динамика доходов от участия в других орг. (YoY)",
        "d7": "Динамика внеоборотных активов (YoY)",
        "debt_on_assets": "Отношение долга к активам",
        "ebit_ltm_diff_prev_q_4": "EBIT LTM - разница за 4 квартала",
        "ebit_ltm_diff_prev_q_4_rel": "EBIT LTM - отн. разница за 4 кв.",
        "ebitda_ltm_diff_prev_q_3": "EBITDA LTM - разница за 3 квартала",
        "ebitda_ltm_diff_prev_q_4": "EBITDA LTM - разница за 4 квартала",
        "fix_asset_diff_prev_q_2": "Основные средства - разница за 2 квартала",
        "fixed_assets_turnover_ratio": "Оборачиваемость внеоборотных активов",
        "fund_diff_max_q_4": "Капитал и резервы - разница с max за 4 кв.",
        "fund_diff_prev_q_4_rel": "Капитал и резервы - отн. разница за 4 кв.",
        "fund_diff_prev_year_q_4": "Капитал и резервы - разница за 4 кв. прошлого года",
        "fund_in_liab_share_qty": "Коэф. финансовой независимости",
        "fund_in_liab_share_qty_diff_prev_q_4": "Коэф. фин. независимости - разница за 4 кв.",
        "fund_rel_liab": "Капитал и резервы / обязательства и капитал",
        "liab_diff_prev_q_4": "Обязательства и капитал - разница за 4 кв.",
        "liab_diff_prev_q_4_rel": "Обязательства и капитал - отн. разница за 4 кв.",
        "long_liab_rel_liab": "Долгосрочные обязательства / обязательства и капитал",
        "other_fund": "Нераспределенная прибыль (непокрытый убыток)",
        "other_fund_diff_prev_q_1": "Нераспр. прибыль - разница за 1 кв.",
        "other_fund_diff_prev_q_2": "Нераспр. прибыль - разница за 2 кв.",
        "other_fund_diff_prev_q_3": "Нераспр. прибыль - разница за 3 кв.",
        "other_fund_diff_prev_q_4": "Нераспр. прибыль - разница за 4 кв.",
        "other_fund_diff_prev_q_4_rel": "Нераспр. прибыль - отн. разница за 4 кв.",
        "other_fund_diff_prev_year_q_4": "Нераспр. прибыль - разница за 4 кв. прошлого года",
        "other_fund_rel_liab": "Нераспр. прибыль / обязательства и капитал",
        "long_liab_ratio_qty_curr_year": "Коэф. долгосрочной задолженности",
        "long_liab_to_asset_qty_curr_year": "Долгосрочные обязательства / активы",
        "short_liquidity_qty_curr_year": "Краткосрочная ликвидность",
        "absolute_liquidity_qty_curr_year": "Коэф. абсолютной ликвидности",
        "own_trnovr_to_cur_asset_qty_curr_year": "Обеспеченность собств. оборотными средствами",
        "other_fund_to_asset_qty_curr_year": "Нераспр. прибыль / активы",
        "turnover_ratio_qty_curr_year": "Рентабельность прибыли до налогообложения",
        "borrowed_to_fund_qty_curr_year": "Заемные средства / капитал и резервы",
        "profit_b_tax_to_cost_sale_qty_curr_year": "Прибыль до налога / себестоимость продаж",
        "fund_to_notrnovr_asset_qty_curr_year": "Капитал / внеоборотные активы",
        "other_cur_asset_share_qty_curr_year": "Доля прочих оборотных активов",
        "debt_due_to_debt_qty_curr_year": "Дебиторская задолженность / долг",
        "acc_pay_to_debt_due_qty_curr_year": "Кредиторская / дебиторская задолженность",
        "notrnovr_asset_to_debt_qty_curr_year": "Внеоборотные активы / долг",
        "gross_to_proceeds_qty_curr_year": "Доходность gross",
        "equity_to_total_assets": "Коэффициент финансовой независимости",
        "funding_ratio": "Коэффициент финансирования",
        "receivables_turnover_ratio": "Оборачиваемость дебиторской задолженности",
        "payables_turnover_ratio": "Оборачиваемость кредиторской задолженности",
        "gross_profit_margin": "Рентабельность продаж (валовая маржа), %",
        "total_assets_turnover_ratio": "Коэффициент оборачиваемости активов",
        "profit_before_tax_margin": "Рентабельность прибыли до налогообложения, %",
        "cash_on_acid_ratio": "Коэффициент абсолютной ликвидности",
        "ebit_margin": "Рентабельность продукции, %",
        "debt_to_ebitda": "Отношение долга к EBITDA",
        "plan_oper_sum_6_rel_asset": "Погашения Сбер 6 мес. / активы",
        "plan_oper_sum_6_rel_cur_fin_invest": "Погашения Сбер 6 мес. / фин. вложения",
        "plan_oper_sum_6_rel_debt_due": "Погашения Сбер 6 мес. / дебиторка",
        "plan_oper_sum_6_rel_provision_fund": "Погашения Сбер 6 мес. / резервный капитал",
        "clear_turnover_sum_3_rel_debt": "Чистая выручка ЕКС+1С 3 мес. / долг",
        "oper_expenses_D_sum_3_rel_debt": "Операционные расходы ЕКС+1С 3 мес. / долг",
        "penalties_D_sum_3_rel_cash": "Штрафы ЕКС+1С 3 мес. / денежные средства",
        "perechisl_fl_D_sum_3_rel_debt": "Переводы на ФЛ 3 мес. / долг",
        "perevod_sobstven_D_sum_3_rel_debt": "Переводы собственных средств 3 мес. / долг",
        "rent_D_sum_3_rel_debt": "Аренда 3 мес. / долг",
        "returns_D_sum_3_rel_other_fund": "Возвраты 3 мес. / нераспр. прибыль",
        "salary_D_sum_3_rel_debt": "Зарплата 3 мес. / долг",
        "taxes_D_sum_3_rel_debt": "Налоги 3 мес. / долг",
        "sum_cur_quart_rel_debt": "Выручка 3 мес. ЕКС / долг",
        "exposure_rel_asset": "Exposure / активы",
    },
    "Выручка": {
        "proceeds_by_q_ltm_rel_prev_q_4": "Выручка LTM / АППГ",
    },
    "Риск сегменты": {
        "is_fzn_risk_segm": "Сегмент ФЖН (финансирование жилой недвижимости)",
    },
}

METADATA_FEATURES = {"inn", "date"}

FINANCE_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in FINANCE_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

# Семантические кластеры для group_nodes и документации
FINANCE_CLUSTERS: Dict[str, List[str]] = {
    "Капитал и резервы": [
        "auth_fund_curr_year", "auth_fund_year_before_last", "other_fund",
        "other_fund_diff_prev_q_1", "other_fund_diff_prev_q_2", "other_fund_diff_prev_q_3",
        "other_fund_diff_prev_q_4", "other_fund_diff_prev_q_4_rel", "other_fund_diff_prev_year_q_4",
        "other_fund_rel_liab", "other_fund_to_asset_qty_curr_year", "fund_rel_liab",
        "fund_in_liab_share_qty", "fund_in_liab_share_qty_diff_prev_q_4",
        "fund_diff_max_q_4", "fund_diff_prev_q_4_rel", "fund_diff_prev_year_q_4",
        "equity_to_total_assets", "funding_ratio", "capital_on_equity_ratio", "d19",
    ],
    "Внеоборотные активы": [
        "fix_asset_curr_year", "fix_asset_curr_year_beginning", "fix_asset_last_year",
        "fix_asset_last_year_beginning", "fix_asset_year_before_last",
        "fix_asset_diff_prev_q_2", "amort_curr_year_beginning",
        "other_notrnovr_asset_curr_year", "other_notrnovr_asset_last_year",
        "fixed_assets_turnover_ratio", "fund_to_notrnovr_asset_qty_curr_year",
        "notrnovr_asset_to_debt_qty_curr_year", "d7", "d3",
    ],
    "Оборотные активы и ликвидность": [
        "cash_curr_year", "cash_curr_year_beginning", "cash_last_year", "cash_year_before_last",
        "inventory_curr_year", "inventory_curr_year_beginning", "inventory_year_before_last",
        "cur_asset_diff_prev_q_3", "other_cur_asset_share_qty_curr_year",
        "short_liquidity_qty_curr_year", "absolute_liquidity_qty_curr_year",
        "cash_on_acid_ratio", "own_trnovr_to_cur_asset_qty_curr_year",
        "ktl_qty_diff_prev_q_4_rel",
    ],
    "P&L и рентабельность": [
        "sale_profit", "profit_b_tax", "ebit", "ebit_margin", "income_other_org",
        "sel_exp_curr_year", "sel_exp_year_before_last", "cost_sale_year_before_last",
        "other_exp_year_before_last", "other_income_last_year_beginning",
        "other_income_year_before_last", "other_tax_curr_year",
        "gross_profit_margin", "profit_before_tax_margin", "turnover_ratio_qty_curr_year",
        "profit_b_tax_to_cost_sale_qty_curr_year", "gross_to_proceeds_qty_curr_year",
        "profit_rel_prev_q_4", "interest_receive_rel_prev_q_4",
        "d30", "d32", "d34", "d35",
        "ebit_ltm_diff_prev_q_4", "ebit_ltm_diff_prev_q_4_rel",
        "ebitda_ltm_diff_prev_q_3", "ebitda_ltm_diff_prev_q_4",
    ],
    "Долг и обязательства": [
        "d21", "d24", "d25", "d26", "d28", "debt_on_assets", "debt_to_ebitda",
        "borrowed_fund_rel_liab", "borrowed_to_fund_qty_curr_year",
        "long_liab_rel_liab", "long_liab_ratio_qty_curr_year",
        "long_liab_to_asset_qty_curr_year", "liab_diff_prev_q_4", "liab_diff_prev_q_4_rel",
        "debt_due_to_debt_qty_curr_year", "acc_pay_to_debt_due_qty_curr_year",
        "var54_q117a_debt_ebit",
    ],
    "Оборачиваемость и масштаб": [
        "asset_diff_prev_q_4", "asset_diff_prev_q_4_rel",
        "total_assets_turnover_ratio", "receivables_turnover_ratio",
        "payables_turnover_ratio", "d11", "exposure_rel_asset",
    ],
    "Выручка": [
        "proceeds_by_q_ltm_rel_prev_q_4", "clear_turnover_sum_3_rel_debt",
        "sum_cur_quart_rel_debt",
    ],
    "Операционные потоки (ЕКС/1С)": [
        "oper_expenses_D_sum_3_rel_debt", "salary_D_sum_3_rel_debt",
        "taxes_D_sum_3_rel_debt", "rent_D_sum_3_rel_debt",
        "penalties_D_sum_3_rel_cash", "perechisl_fl_D_sum_3_rel_debt",
        "perevod_sobstven_D_sum_3_rel_debt", "returns_D_sum_3_rel_other_fund",
    ],
    "Плановые погашения (Сбер)": [
        "plan_oper_sum_6_rel_asset", "plan_oper_sum_6_rel_cur_fin_invest",
        "plan_oper_sum_6_rel_debt_due", "plan_oper_sum_6_rel_provision_fund",
    ],
    "Риск-сегменты и регуляторика": [
        "is_fzn_risk_segm", "var01_cash_to_asset1",
    ],
}


def build_finance_causal_links() -> CausalLinks:
    """
    Causal graph модуля «Финансы».

    Принципы:
      1. Балансовые статьи (beginning -> current) задают временную структуру.
      2. P&L: себестоимость/расходы -> прибыль от продаж -> PBT -> EBIT -> маржи/LTM.
      3. Капитал/активы -> коэффициенты (fit_missing_links дообучит линейные связи).
      4. Долг + операционные потоки -> stress-метрики (отношения к долгу/кэшу).
      5. Выручка -> оборачиваемость и покрытие долга.

    Рёбра без явной f() дообучаются через graph.fit_missing_links(X, method='linear').
    """
    links = CausalLinks()

    # --- 1. Временная структура баланса ---
    links.add_causes_effects("fix_asset_year_before_last", "fix_asset_last_year_beginning")
    links.add_causes_effects("fix_asset_last_year_beginning", "fix_asset_last_year")
    links.add_causes_effects("fix_asset_curr_year_beginning", "fix_asset_curr_year")
    links.add_causes_effects("fix_asset_last_year", "fix_asset_curr_year")
    links.add_causes_effects("amort_curr_year_beginning", "fix_asset_curr_year")
    links.add_causes_effects("cash_year_before_last", "cash_last_year")
    links.add_causes_effects("cash_curr_year_beginning", "cash_curr_year")
    links.add_causes_effects("cash_last_year", "cash_curr_year")
    links.add_causes_effects("inventory_year_before_last", "inventory_curr_year_beginning")
    links.add_causes_effects("inventory_curr_year_beginning", "inventory_curr_year")
    links.add_causes_effects("other_notrnovr_asset_last_year", "other_notrnovr_asset_curr_year")
    links.add_causes_effects("auth_fund_year_before_last", "auth_fund_curr_year")
    links.add_causes_effects("auth_fund_curr_year", "other_fund")

    # --- 2. P&L цепочка ---
    links.add_causes_effects(
        ["cost_sale_year_before_last", "sel_exp_curr_year", "sel_exp_year_before_last"],
        ["sale_profit", "d30", "d32"],
    )
    links.add_causes_effects("sale_profit", [
        "profit_b_tax", "d34", "gross_to_proceeds_qty_curr_year",
    ])
    links.add_causes_effects("other_income_year_before_last", "other_income_last_year_beginning")
    links.add_causes_effects(
        ["other_income_last_year_beginning", "other_income_year_before_last",
         "interest_receive_rel_prev_q_4"],
        "profit_b_tax",
    )
    links.add_causes_effects(
        ["profit_b_tax", "income_other_org", "other_exp_year_before_last"],
        "ebit",
    )
    links.add_causes_effects("ebit", [
        "ebit_margin", "profit_before_tax_margin", "turnover_ratio_qty_curr_year",
        "ebit_ltm_diff_prev_q_4", "ebit_ltm_diff_prev_q_4_rel",
        "ebitda_ltm_diff_prev_q_3", "ebitda_ltm_diff_prev_q_4",
        "debt_to_ebitda", "var54_q117a_debt_ebit",
    ])
    links.add_causes_effects("income_other_org", "d35")

    # --- 2a. Чистая прибыль и маржинальность ---
    links.add_causes_effects(
        ["profit_b_tax", "other_tax_curr_year"],
        "profit_rel_prev_q_4",
    )
    links.add_causes_effects(
        ["profit_b_tax", "cost_sale_year_before_last"],
        "profit_b_tax_to_cost_sale_qty_curr_year",
    )

    # --- 3. Активы -> динамики и оборачиваемость ---
    links.add_causes_effects(
        ["fix_asset_curr_year", "other_notrnovr_asset_curr_year"],
        ["d7", "d3", "fix_asset_diff_prev_q_2", "fixed_assets_turnover_ratio",
         "fund_to_notrnovr_asset_qty_curr_year"],
    )
    links.add_causes_effects(
        ["cash_curr_year", "inventory_curr_year"],
        ["cur_asset_diff_prev_q_3", "short_liquidity_qty_curr_year",
         "absolute_liquidity_qty_curr_year", "cash_on_acid_ratio",
         "own_trnovr_to_cur_asset_qty_curr_year", "ktl_qty_diff_prev_q_4_rel",
         "other_cur_asset_share_qty_curr_year"],
    )
    links.add_causes_effects(
        ["fix_asset_curr_year", "cash_curr_year", "inventory_curr_year",
         "other_notrnovr_asset_curr_year"],
        ["asset_diff_prev_q_4", "asset_diff_prev_q_4_rel", "total_assets_turnover_ratio"],
    )

    # --- 4. Капитал и фин. независимость ---
    links.add_causes_effects(
        ["auth_fund_curr_year", "other_fund"],
        ["fund_rel_liab", "fund_in_liab_share_qty", "equity_to_total_assets",
         "funding_ratio", "capital_on_equity_ratio", "other_fund_rel_liab",
         "other_fund_to_asset_qty_curr_year", "d19"],
    )
    links.add_causes_effects("other_fund", [
        "other_fund_diff_prev_q_1", "other_fund_diff_prev_q_2", "other_fund_diff_prev_q_3",
        "other_fund_diff_prev_q_4", "other_fund_diff_prev_q_4_rel",
        "other_fund_diff_prev_year_q_4", "returns_D_sum_3_rel_other_fund",
    ])
    links.add_causes_effects(
        ["fund_rel_liab", "fund_in_liab_share_qty"],
        ["fund_diff_max_q_4", "fund_diff_prev_q_4_rel", "fund_diff_prev_year_q_4",
         "fund_in_liab_share_qty_diff_prev_q_4"],
    )

    # --- 5. Долг и обязательства ---
    links.add_causes_effects("d21", ["d24", "borrowed_fund_rel_liab", "long_liab_rel_liab"])
    links.add_causes_effects("d25", ["d28", "borrowed_to_fund_qty_curr_year"])
    links.add_causes_effects("d26", ["payables_turnover_ratio", "acc_pay_to_debt_due_qty_curr_year"])
    links.add_causes_effects("d11", ["receivables_turnover_ratio", "debt_due_to_debt_qty_curr_year"])
    links.add_causes_effects(
        ["d24", "d28", "borrowed_fund_rel_liab"],
        ["debt_on_assets", "long_liab_ratio_qty_curr_year",
         "long_liab_to_asset_qty_curr_year", "liab_diff_prev_q_4", "liab_diff_prev_q_4_rel"],
    )
    links.add_causes_effects(
        ["debt_on_assets", "debt_to_ebitda", "var54_q117a_debt_ebit"],
        ["notrnovr_asset_to_debt_qty_curr_year"],
    )

    # --- 6. Выручка -> покрытие долга ---
    links.add_causes_effects("proceeds_by_q_ltm_rel_prev_q_4", "gross_profit_margin")
    links.add_causes_effects(
        ["proceeds_by_q_ltm_rel_prev_q_4", "debt_on_assets"],
        ["clear_turnover_sum_3_rel_debt", "sum_cur_quart_rel_debt"],
    )

    # --- 7. Операционный cash stress (ЕКС/1С) ---
    eks_outflows = [
        "oper_expenses_D_sum_3_rel_debt", "salary_D_sum_3_rel_debt",
        "taxes_D_sum_3_rel_debt", "rent_D_sum_3_rel_debt",
        "perechisl_fl_D_sum_3_rel_debt", "perevod_sobstven_D_sum_3_rel_debt",
    ]
    links.add_causes_effects("debt_on_assets", eks_outflows)
    links.add_causes_effects("cash_curr_year", ["penalties_D_sum_3_rel_cash"])
    links.add_causes_effects(
        eks_outflows + ["clear_turnover_sum_3_rel_debt", "sum_cur_quart_rel_debt"],
        "debt_to_ebitda",
    )

    # --- 8. Плановые погашения ---
    links.add_causes_effects(
        ["asset_diff_prev_q_4", "cash_curr_year", "debt_on_assets"],
        ["plan_oper_sum_6_rel_asset", "plan_oper_sum_6_rel_debt_due",
         "plan_oper_sum_6_rel_provision_fund", "plan_oper_sum_6_rel_cur_fin_invest"],
    )

    # --- 9. Сегмент и регуляторика ---
    links.add_causes_effects("is_fzn_risk_segm", [
        "exposure_rel_asset", "plan_oper_sum_6_rel_asset", "debt_on_assets",
    ])
    links.add_causes_effects("cash_curr_year", "var01_cash_to_asset1")

    # --- 10. Кросс-модульные якоря (exposure) ---
    links.add_causes_effects(
        ["asset_diff_prev_q_4", "debt_on_assets"],
        "exposure_rel_asset",
    )

    return links


def build_finance_spec(
    n_estimators: int = 120,
    max_depth: int = 4,
    random_state: int = 101,
) -> BaseModelSpec:
    """Спецификация XGB первого уровня для домена «finance».

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_finance``,
        ``features=FINANCE_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_finance",
        domain="finance",
        features=list(FINANCE_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.85,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def finance_catalog_dataframe():
    """Таблица каталога finance для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in FINANCE_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in FINANCE_CLUSTERS.items() if name in fs),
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
