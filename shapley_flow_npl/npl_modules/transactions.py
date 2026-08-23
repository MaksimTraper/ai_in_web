"""
Модуль №4 — Транзакции (transactions, ЕКС / 1С / картотека).

Каталог признаков, семантические кластеры и causal graph для Shapley Flow.
"""
from typing import Dict, List, Optional, Tuple

from ._causal_links import CausalLinks
from stacking_flow_utils import BaseModelSpec

TRANSACTIONS_CATALOG: Dict[str, Dict[str, str]] = {
    "null": {"inn": "ИНН", "date": "Дата"},
    "Денежные потоки": {
        "cash_flow_balance_rel_diff_mean_3": "Отн. разница денежного потока и среднего за 3 мес.",
        "cash_flow_balance_rel_diff_mean_6": "Отн. разница денежного потока и среднего за 6 мес.",
    },
    "Другое": {
        "count_cart_2_cr_rel_appg_sum_1": "Исходящие К2 / сумма 1 мес. АППГ",
        "count_cart_2_cr_rel_mean_3": "Исходящие К2 / среднее 3 мес.",
        "count_cart_2_cr_rel_median_6": "Исходящие К2 / медиана 6 мес.",
        "count_cart_cr_rel_mean_12": "Исходящие К1 / среднее 12 мес.",
        "count_cart_cr_rel_mean_3": "Исходящие К1 / среднее 3 мес.",
        "count_cart_cr_rel_mean_6": "Исходящие К1 / среднее 6 мес.",
        "count_cart_db_rel_appg_sum_1": "Постановки К1 / сумма 1 мес. АППГ",
        "count_cart_db_rel_mean_6": "Постановки К1 / среднее 6 мес.",
        "count_cart_db_rel_median_12": "Постановки К1 / медиана 12 мес.",
        "count_cart_db_rel_median_6": "Постановки К1 / медиана 6 мес.",
        "count_cart_db_rel_prev_1": "Постановки К1 / пред. месяц",
        "has_cart_cr_max_3": "Входящие К1 — max 3 мес.",
        "has_cart_cr_max_6": "Входящие К1 — max 6 мес.",
        "has_cart_db_max_3": "Исходящие К1 — max 3 мес.",
        "other_D_rel_mean_12": "Прочие выплаты / среднее 12 мес.",
        "other_D_rel_mean_3": "Прочие выплаты / среднее 3 мес.",
        "other_D_rel_mean_6": "Прочие выплаты / среднее 6 мес.",
        "other_D_rel_median_12": "Прочие выплаты / медиана 12 мес.",
        "other_D_rel_median_3": "Прочие выплаты / медиана 3 мес.",
        "other_D_rel_median_6": "Прочие выплаты / медиана 6 мес.",
        "other_D_rel_prev_1": "Прочие выплаты / пред. месяц",
        "other_D_rel_prev_12": "Прочие выплаты / 12 мес. назад",
        "receive_loan_sum_20": "Возврат долга за 20 дней — сумма",
        "receive_loan_sum_5": "Возврат долга за 5 дней — сумма",
        "receive_loan_sum_binary_10": "Факт возврата долга за 10 дней",
        "receive_loan_sum_binary_20": "Факт возврата долга за 20 дней",
        "receive_loan_sum_binary_5": "Факт возврата долга за 5 дней",
        "receive_payment_sum_binary_10": "Факт возврата платежа за 10 дней (касс. разрыв)",
        "receive_payment_sum_binary_20": "Факт возврата платежа за 20 дней",
    },
    "Картотека": {
        "count_cart_2_cr_rel_appg_sum_3": "Исходящие К2 / сумма 3 мес. АППГ",
        "count_cart_2_cr_rel_mean_12": "Исходящие К2 / среднее 12 мес.",
        "count_cart_2_cr_rel_mean_6": "Исходящие К2 / среднее 6 мес.",
        "count_cart_2_cr_rel_prev_1": "Исходящие К2 / пред. месяц",
        "count_cart_2_db_rel_appg_sum_1": "Постановки К2 / сумма 1 мес. АППГ",
        "count_cart_2_db_rel_appg_sum_3": "Постановки К2 / сумма 3 мес. АППГ",
        "count_cart_2_db_rel_mean_12": "Постановки К2 / среднее 12 мес.",
        "count_cart_2_db_rel_mean_12_rel_industry_mean": "Постановки К2 / среднее 12 мес. / отрасль",
        "count_cart_2_db_rel_mean_3": "Постановки К2 / среднее 3 мес.",
        "count_cart_2_db_rel_mean_6": "Постановки К2 / среднее 6 мес.",
        "count_cart_2_db_rel_median_6": "Постановки К2 / медиана 6 мес.",
        "count_cart_2_db_rel_median_6_rel_industry_mean": "Постановки К2 / медиана 6 мес. / отрасль",
        "count_cart_2_db_rel_prev_1": "Постановки К2 / пред. месяц",
        "count_cart_2_db_rel_prev_1_rel_industry_mean": "Постановки К2 / пред. мес. / отрасль",
        "count_cart_db_rel_appg_sum_3": "Постановки К1 / сумма 3 мес. АППГ",
        "count_cart_db_rel_mean_12": "Постановки К1 / среднее 12 мес.",
        "count_cart_db_rel_mean_3": "Постановки К1 / среднее 3 мес.",
        "has_cart_2_cr_max_12": "Входящие К2 — max 12 мес.",
        "has_cart_2_cr_max_3": "Входящие К2 — max 3 мес.",
        "has_cart_2_cr_max_6": "Входящие К2 — max 6 мес.",
        "has_cart_2_db_max_12": "Исходящие К2 — max 12 мес.",
        "has_cart_2_db_max_3": "Исходящие К2 — max 3 мес.",
        "has_cart_2_db_max_6": "Исходящие К2 — max 6 мес.",
        "has_cart_cr_max_12": "Входящие К1 — max 12 мес.",
        "has_cart_db_max_12": "Исходящие К1 — max 12 мес.",
        "has_cart_db_max_6": "Исходящие К1 — max 6 мес.",
        "sum_cart_2_db_sum_12_rel_rev": "Сумма исходящих К2 за 12 мес. / выручка",
        "sum_cart_db_sum_12_rel_rev": "Сумма исходящих К1 за 12 мес. / выручка",
    },
    "Контрагенты": {
        "counterparties_quantity": "Контрагенты 3 мес. / контрагенты 4–6 мес.",
    },
    "Дивиденды (уплата)": {
        "dividends_D_rel_mean_12": "Дивиденды уплата / среднее 12 мес.",
        "dividends_D_rel_mean_3": "Дивиденды уплата / среднее 3 мес.",
        "dividends_D_rel_mean_6": "Дивиденды уплата / среднее 6 мес.",
        "dividends_D_rel_median_12": "Дивиденды уплата / медиана 12 мес.",
        "dividends_D_rel_median_3": "Дивиденды уплата / медиана 3 мес.",
        "dividends_D_rel_median_6": "Дивиденды уплата / медиана 6 мес.",
        "dividends_D_rel_prev_1": "Дивиденды уплата / пред. месяц",
        "dividends_D_rel_prev_12": "Дивиденды уплата / 12 мес. назад",
        "dividends_D_sum_12_rel_profit_ltm": "Дивиденды 12 мес. / чистая прибыль LTM",
    },
    "Дивиденды (получение)": {
        "dividends_K_rel_mean_12": "Дивиденды получение / среднее 12 мес.",
        "dividends_K_rel_mean_3": "Дивиденды получение / среднее 3 мес.",
        "dividends_K_rel_mean_6": "Дивиденды получение / среднее 6 мес.",
        "dividends_K_rel_median_12": "Дивиденды получение / медиана 12 мес.",
        "dividends_K_rel_median_3": "Дивиденды получение / медиана 3 мес.",
        "dividends_K_rel_median_6": "Дивиденды получение / медиана 6 мес.",
        "dividends_K_rel_prev_1": "Дивиденды получение / пред. месяц",
        "dividends_K_rel_prev_12": "Дивиденды получение / 12 мес. назад",
    },
    "Выручка": {
        "dynamic_oborot_act": "Выручка Сбер 3 мес. / пред. 3 мес.",
        "sum_cur_quart_income_season": "Выручка 3 мес. / АППГ (ЕКС)",
        "sum_cur_quart_income_trend_cond": "Выручка 3 мес. / тренд 6 мес. (ЕКС)",
    },
    "Просрочки ctm": {
        "other_banks_delays_D_max_12": "Просрочки др. банки — факт max 12 мес.",
        "other_banks_delays_D_max_3": "Просрочки др. банки — факт max 3 мес.",
        "other_banks_delays_D_max_6": "Просрочки др. банки — факт max 6 мес.",
    },
    "Штрафы (уплата)": {
        "penalties_D_rel_mean_12": "Штрафы уплата / среднее 12 мес.",
        "penalties_D_rel_mean_3": "Штрафы уплата / среднее 3 мес.",
        "penalties_D_rel_mean_6": "Штрафы уплата / среднее 6 мес.",
        "penalties_D_rel_median_12": "Штрафы уплата / медиана 12 мес.",
        "penalties_D_rel_median_3": "Штрафы уплата / медиана 3 мес.",
        "penalties_D_rel_median_6": "Штрафы уплата / медиана 6 мес.",
        "penalties_D_rel_oper_expenses_D": "Штрафы / операционные расходы",
        "penalties_D_rel_prev_1": "Штрафы уплата / пред. месяц",
        "penalties_D_rel_prev_12": "Штрафы уплата / 12 мес. назад",
        "penalties_D_rel_revenue_cur": "Штрафы / выручка",
        "penalties_D_sum_3_rel_revenue_cur_mean_kvartal": "Штрафы 3 мес. / ср. кв. выручка",
    },
    "Штрафы (получение)": {
        "penalties_K_rel_mean_12": "Штрафы получение / среднее 12 мес.",
        "penalties_K_rel_mean_3": "Штрафы получение / среднее 3 мес.",
        "penalties_K_rel_mean_6": "Штрафы получение / среднее 6 мес.",
        "penalties_K_rel_median_12": "Штрафы получение / медиана 12 мес.",
        "penalties_K_rel_median_3": "Штрафы получение / медиана 3 мес.",
        "penalties_K_rel_median_6": "Штрафы получение / медиана 6 мес.",
        "penalties_K_rel_prev_1": "Штрафы получение / пред. месяц",
        "penalties_K_rel_prev_12": "Штрафы получение / 12 мес. назад",
        "penalties_K_rel_revenue_cur": "Штрафы получение / выручка",
    },
    "Перечисления ФЛ": {
        "perechisl_fl_D_rel_mean_12": "Перечисления на ФЛ / среднее 12 мес.",
        "perechisl_fl_D_rel_mean_6": "Перечисления на ФЛ / среднее 6 мес.",
        "perechisl_fl_D_rel_median_12": "Перечисления на ФЛ / медиана 12 мес.",
        "perechisl_fl_D_rel_prev_12": "Перечисления на ФЛ / 12 мес. назад",
    },
    "Перевод собственных средств": {
        "perevod_sobstven_D_rel_mean_12": "Переводы собств. средств / среднее 12 мес.",
        "perevod_sobstven_D_rel_mean_3": "Переводы собств. средств / среднее 3 мес.",
        "perevod_sobstven_D_rel_mean_6": "Переводы собств. средств / среднее 6 мес.",
        "perevod_sobstven_D_rel_median_12": "Переводы собств. средств / медиана 12 мес.",
        "perevod_sobstven_D_rel_median_3": "Переводы собств. средств / медиана 3 мес.",
        "perevod_sobstven_D_rel_median_6": "Переводы собств. средств / медиана 6 мес.",
        "perevod_sobstven_D_rel_prev_1": "Переводы собств. средств / пред. месяц",
        "perevod_sobstven_D_rel_prev_12": "Переводы собств. средств / 12 мес. назад",
    },
    "Займы": {"receive_loan_sum_10": "Возврат долга за 10 дней — сумма"},
    "Возврат": {
        "receive_payment_sum_10": "Возврат платежа 10 дней — сумма",
        "receive_payment_sum_20": "Возврат платежа 20 дней — сумма",
        "receive_payment_sum_5": "Возврат платежа 5 дней — сумма",
        "returns_D_rel_mean_12": "Возвраты уплата / среднее 12 мес.",
        "returns_D_rel_mean_3": "Возвраты уплата / среднее 3 мес.",
        "returns_D_rel_mean_6": "Возвраты уплата / среднее 6 мес.",
        "returns_D_rel_median_12": "Возвраты уплата / медиана 12 мес.",
        "returns_D_rel_median_3": "Возвраты уплата / медиана 3 мес.",
        "returns_D_rel_median_6": "Возвраты уплата / медиана 6 мес.",
        "returns_D_rel_prev_1": "Возвраты уплата / пред. месяц",
        "returns_D_rel_prev_12": "Возвраты уплата / 12 мес. назад",
        "returns_K_rel_mean_12": "Возвраты получение / среднее 12 мес.",
        "returns_K_rel_mean_3": "Возвраты получение / среднее 3 мес.",
        "returns_K_rel_mean_6": "Возвраты получение / среднее 6 мес.",
        "returns_K_rel_median_12": "Возвраты получение / медиана 12 мес.",
        "returns_K_rel_median_3": "Возвраты получение / медиана 3 мес.",
        "returns_K_rel_median_6": "Возвраты получение / медиана 6 мес.",
        "returns_K_rel_prev_1": "Возвраты получение / пред. месяц",
        "returns_K_rel_prev_12": "Возвраты получение / 12 мес. назад",
    },
    "Взыскания ctm": {
        "recoveries_D_rel_net_assets": "Взыскания / чистые активы (ФОК)",
        "recoveries_D_rel_revenue_cur_mean_kvartal": "Взыскания / ср. кв. выручка",
    },
    "Аренда": {
        "rent_D_rel_mean_12": "Аренда / среднее 12 мес.",
        "rent_D_rel_mean_3": "Аренда / среднее 3 мес.",
        "rent_D_rel_mean_6": "Аренда / среднее 6 мес.",
        "rent_D_rel_median_12": "Аренда / медиана 12 мес.",
        "rent_D_rel_median_3": "Аренда / медиана 3 мес.",
        "rent_D_rel_median_6": "Аренда / медиана 6 мес.",
        "rent_D_rel_prev_1": "Аренда / пред. месяц",
        "rent_D_rel_prev_12": "Аренда / 12 мес. назад",
    },
    "Зарплата": {"salary_D_rel_prev_12": "Зарплата / 12 мес. назад"},
    "Ограничения": {
        "share_claim_12": "Ограничения ФНС 12 мес. / чистые активы",
        "share_claim_6": "Ограничения ФНС 6 мес. / чистые активы",
    },
    "Субсидии": {
        "subsidies_K_rel_mean_12": "Субсидии / среднее 12 мес.",
        "subsidies_K_rel_mean_3": "Субсидии / среднее 3 мес.",
        "subsidies_K_rel_mean_6": "Субсидии / среднее 6 мес.",
        "subsidies_K_rel_median_12": "Субсидии / медиана 12 мес.",
        "subsidies_K_rel_median_3": "Субсидии / медиана 3 мес.",
        "subsidies_K_rel_median_6": "Субсидии / медиана 6 мес.",
        "subsidies_K_rel_prev_1": "Субсидии / пред. месяц",
        "subsidies_K_rel_prev_12": "Субсидии / 12 мес. назад",
    },
    "Налоги (уплата)": {"taxes_D_rel_mean_12": "Налоги / среднее 12 мес."},
    "Займы (расходы)": {
        "zaimi_D_rel_mean_12": "Займы расход / среднее 12 мес.",
        "zaimi_D_rel_mean_3": "Займы расход / среднее 3 мес.",
        "zaimi_D_rel_mean_6": "Займы расход / среднее 6 мес.",
        "zaimi_D_rel_median_12": "Займы расход / медиана 12 мес.",
        "zaimi_D_rel_median_3": "Займы расход / медиана 3 мес.",
        "zaimi_D_rel_median_6": "Займы расход / медиана 6 мес.",
        "zaimi_D_rel_prev_1": "Займы расход / пред. месяц",
        "zaimi_D_rel_prev_12": "Займы расход / 12 мес. назад",
    },
    "Займы (доходы)": {
        "zaimi_K_rel_mean_12": "Займы доход / среднее 12 мес.",
        "zaimi_K_rel_median_12": "Займы доход / медиана 12 мес.",
        "zaimi_K_rel_prev_1": "Займы доход / пред. месяц",
        "zaimi_K_rel_prev_12": "Займы доход / 12 мес. назад",
        "zaimi_K_to_short_liab": "Привлечённые займы / краткосрочные обязательства",
    },
    "Риск сегменты": {"is_fzn_risk_segm": "Сегмент ФЖН"},
    "ОФД": {
        "plan_dev_sum_sell_total_3": "Выручка 3 мес. / погашения 3 мес.",
        "plan_dev_sum_sell_total_6": "Выручка 6 мес. / погашения 6 мес.",
    },
    "Оборотные средства": {
        "clear_turnover_rel_mean_12": "Чистая выручка / среднее 12 мес.",
        "clear_turnover_rel_prev_12": "Чистая выручка / 12 мес. назад",
        "clear_turnover_share_rel_appg_mean_6": "Доля чистой выручки / АППГ 6 мес.",
        "cred_turnover_rel_appg_mean_3": "Оборотные средства / АППГ 3 мес.",
        "cred_turnover_rel_mean_12": "Оборотные средства / среднее 12 мес.",
        "cred_turnover_rel_median_12": "Оборотные средства / медиана 12 мес.",
        "plan_dev_clear_sum_6": "Чистая выручка 6 мес. / погашения 6 мес.",
        "turnover_share": "Доля оборотных средств",
        "turnover_share_rel_appg_median_12": "Доля оборотных средств / медиана АППГ 12 мес.",
    },
}

METADATA_FEATURES = {"inn", "date"}

TRANSACTIONS_MODEL_FEATURES: List[str] = [
    feat
    for group, feats in TRANSACTIONS_CATALOG.items()
    for feat in feats
    if feat not in METADATA_FEATURES
]

# Правила отнесения признака к семантическому кластеру: (кластер, предикат).
# Порядок важен — берётся первое совпадение. Правила вместо явного списка,
# чтобы разметка не расходилась с каталогом при добавлении признаков.
_CLUSTER_RULES = (  # type: Tuple[Tuple[str, Tuple[str, ...]], ...]
    ("Картотека К1/К2 (stress)", ("count_cart", "has_cart", "sum_cart")),
    ("Кассовый разрыв и возвраты", ("receive_", "cash_flow_balance")),
    ("Просрочки и взыскания (CTM)", ("other_banks_delays", "recoveries_")),
    ("Ограничения ФНС", ("share_claim",)),
    ("Контрагенты", ("counterparties_",)),
    ("Риск-сегменты", ("is_fzn_risk_segm",)),
    ("Оборот и выручка", (
        "clear_turnover", "cred_turnover", "turnover_share",
        "plan_dev", "dynamic_oborot", "sum_cur_quart_income",
    )),
)


def _cluster_for(name: str) -> str:
    """Семантический кластер транзакционного признака по префиксу/потоку ЕКС."""
    for cluster, prefixes in _CLUSTER_RULES:
        if name.startswith(prefixes):
            return cluster
    # потоки ЕКС: _K_ — поступления, _D_ — выплаты
    if "_K_" in name or name.endswith("_K"):
        return "Входящие потоки"
    if "_D_" in name or name.endswith("_D"):
        return "Исходящие потоки (расходы)"
    return "Прочее"


def _build_clusters() -> Dict[str, List[str]]:
    """Разложить ``TRANSACTIONS_MODEL_FEATURES`` по семантическим кластерам."""
    clusters: Dict[str, List[str]] = {}
    for name in TRANSACTIONS_MODEL_FEATURES:
        clusters.setdefault(_cluster_for(name), []).append(name)
    return clusters


TRANSACTIONS_CLUSTERS: Dict[str, List[str]] = _build_clusters()


# Потоки ЕКС/1С: якорь (самое свежее наблюдение) -> скользящие окна и YoY.
# Ключ — префикс потока, значение — суффикс якорного признака в источнике.
_FLOW_ANCHORS = {  # type: Dict[str, str]
    "penalties_D": "rel_prev_1",
    "penalties_K": "rel_prev_1",
    "rent_D": "rel_prev_1",
    "perevod_sobstven_D": "rel_prev_1",
    "perechisl_fl_D": "rel_mean_6",  # rel_prev_1 отсутствует в источнике
    "zaimi_D": "rel_prev_1",
    "zaimi_K": "rel_prev_1",
    "dividends_D": "rel_prev_1",
    "dividends_K": "rel_prev_1",
    "other_D": "rel_prev_1",
    "returns_D": "rel_prev_1",
    "returns_K": "rel_prev_1",
    "subsidies_K": "rel_prev_1",
}

_FLOW_WINDOWS = (  # type: Tuple[str, ...]
    "rel_mean_3", "rel_mean_6", "rel_mean_12",
    "rel_median_3", "rel_median_6", "rel_median_12",
    "rel_prev_12",
)


def _add_flow_temporal_links(links: CausalLinks) -> None:
    """Якорь потока -> его скользящие окна (только существующие признаки)."""
    available = set(TRANSACTIONS_MODEL_FEATURES)
    for prefix, anchor_suffix in _FLOW_ANCHORS.items():
        anchor = f"{prefix}_{anchor_suffix}"
        if anchor not in available:
            continue
        targets = []
        for suffix in _FLOW_WINDOWS:
            name = "{0}_{1}".format(prefix, suffix)
            if name in available and name != anchor:
                targets.append(name)
        if targets:
            links.add_causes_effects(anchor, targets)


def build_transactions_causal_links() -> CausalLinks:
    """
    Causal graph модуля «Транзакции».

    Принципы:
      1. Картотека: постановки (db) -> движения по картотеке (cr), K1 -> K2 эскалация.
      2. Потоки ЕКС: якорное наблюдение -> скользящие окна (_add_flow_temporal_links).
      3. Входящие потоки (K) — источники ликвидности -> кассовый разрыв.
      4. Обязательные платежи (ст. 855 ГК РФ) -> картотека K2 / ограничения ФНС.
      5. Внешний стресс (просрочки др. банков, ФНС) -> картотека.
    """
    links = CausalLinks()

    # --- 1a. Картотека K1: постановки (db) ---
    links.add_causes_effects("count_cart_db_rel_prev_1", [
        "count_cart_db_rel_mean_3", "count_cart_db_rel_mean_6", "count_cart_db_rel_mean_12",
        "count_cart_db_rel_median_6", "count_cart_db_rel_median_12",
        "count_cart_db_rel_appg_sum_1", "count_cart_db_rel_appg_sum_3",
        "has_cart_db_max_3",
    ])
    links.add_causes_effects("has_cart_db_max_3", ["has_cart_db_max_6", "has_cart_db_max_12"])

    # --- 1b. Картотека K2: постановки (db) ---
    links.add_causes_effects("count_cart_2_db_rel_prev_1", [
        "count_cart_2_db_rel_mean_3", "count_cart_2_db_rel_mean_6",
        "count_cart_2_db_rel_mean_12", "count_cart_2_db_rel_median_6",
        "count_cart_2_db_rel_appg_sum_1", "count_cart_2_db_rel_appg_sum_3",
        "count_cart_2_db_rel_mean_12_rel_industry_mean",
        "count_cart_2_db_rel_median_6_rel_industry_mean",
        "count_cart_2_db_rel_prev_1_rel_industry_mean",
        "has_cart_2_db_max_3",
    ])
    links.add_causes_effects("has_cart_2_db_max_3", ["has_cart_2_db_max_6", "has_cart_2_db_max_12"])

    # --- 1c. Эскалация очередности: K1 -> K2 ---
    links.add_causes_effects(
        ["count_cart_db_rel_prev_1", "has_cart_db_max_3"],
        ["count_cart_2_db_rel_prev_1", "has_cart_2_db_max_3"],
    )

    # --- 1d. Постановки (db) -> движения по картотеке (cr) ---
    links.add_causes_effects("count_cart_db_rel_prev_1", ["count_cart_cr_rel_mean_3"])
    links.add_causes_effects("count_cart_cr_rel_mean_3", [
        "count_cart_cr_rel_mean_6", "count_cart_cr_rel_mean_12", "has_cart_cr_max_3",
    ])
    links.add_causes_effects("count_cart_2_db_rel_prev_1", ["count_cart_2_cr_rel_prev_1"])
    links.add_causes_effects("count_cart_2_cr_rel_prev_1", [
        "count_cart_2_cr_rel_mean_3", "count_cart_2_cr_rel_mean_6",
        "count_cart_2_cr_rel_mean_12", "count_cart_2_cr_rel_median_6",
        "count_cart_2_cr_rel_appg_sum_1", "count_cart_2_cr_rel_appg_sum_3",
        "has_cart_2_cr_max_3",
    ])
    links.add_causes_effects("has_cart_cr_max_3", [
        "has_cart_cr_max_6", "has_cart_cr_max_12", "has_cart_2_cr_max_3",
    ])
    links.add_causes_effects("has_cart_2_cr_max_3", ["has_cart_2_cr_max_6", "has_cart_2_cr_max_12"])

    # --- 1e. Объём картотеки относительно выручки ---
    links.add_causes_effects(
        ["count_cart_db_rel_mean_12", "count_cart_2_db_rel_mean_12"],
        ["sum_cart_db_sum_12_rel_rev", "sum_cart_2_db_sum_12_rel_rev"],
    )
    links.add_causes_effects(
        ["count_cart_db_rel_prev_1", "count_cart_2_db_rel_prev_1"],
        ["cash_flow_balance_rel_diff_mean_3", "cash_flow_balance_rel_diff_mean_6"],
    )

    # --- 2. Кассовый разрыв ---
    links.add_causes_effects(
        ["count_cart_db_rel_prev_1", "cash_flow_balance_rel_diff_mean_3"],
        ["receive_payment_sum_binary_10", "receive_payment_sum_binary_20",
         "receive_loan_sum_binary_5", "receive_loan_sum_binary_10"],
    )
    links.add_causes_effects(
        ["receive_loan_sum_binary_5", "receive_loan_sum_binary_10", "receive_loan_sum_binary_20"],
        ["receive_loan_sum_5", "receive_loan_sum_10", "receive_loan_sum_20"],
    )
    links.add_causes_effects(
        ["receive_payment_sum_binary_10", "receive_payment_sum_binary_20"],
        ["receive_payment_sum_5", "receive_payment_sum_10", "receive_payment_sum_20"],
    )

    # --- 3. Выручка и оборот ---
    links.add_causes_effects("dynamic_oborot_act", [
        "sum_cur_quart_income_season", "sum_cur_quart_income_trend_cond",
        "clear_turnover_rel_mean_12", "clear_turnover_rel_prev_12",
        "cred_turnover_rel_mean_12", "cred_turnover_rel_median_12",
        "cred_turnover_rel_appg_mean_3",
    ])
    links.add_causes_effects(
        ["clear_turnover_rel_mean_12", "cred_turnover_rel_mean_12"],
        ["turnover_share", "turnover_share_rel_appg_median_12",
         "plan_dev_clear_sum_6", "plan_dev_sum_sell_total_6"],
    )

    # --- 4. Потоки ЕКС: temporal fan-out ---
    _add_flow_temporal_links(links)

    # --- 4a. Нормировки потоков на выручку / расходы ---
    links.add_causes_effects("penalties_D_rel_prev_1", [
        "penalties_D_rel_revenue_cur", "penalties_D_rel_oper_expenses_D",
        "penalties_D_sum_3_rel_revenue_cur_mean_kvartal",
    ])
    links.add_causes_effects("penalties_K_rel_prev_1", ["penalties_K_rel_revenue_cur"])
    links.add_causes_effects("dividends_D_rel_prev_1", ["dividends_D_sum_12_rel_profit_ltm"])

    # --- 4b. Обязательные платежи (ст. 855 ГК РФ: 2-я очередь) ---
    links.add_causes_effects("taxes_D_rel_mean_12", ["share_claim_6", "count_cart_2_db_rel_prev_1"])
    links.add_causes_effects("salary_D_rel_prev_12", [
        "count_cart_2_db_rel_prev_1", "perechisl_fl_D_rel_mean_6",
    ])

    # --- 5. Просрочки др. банков -> картотека / возвраты ---
    links.add_causes_effects("other_banks_delays_D_max_3", [
        "other_banks_delays_D_max_6", "other_banks_delays_D_max_12",
        "count_cart_db_rel_prev_1", "receive_loan_sum_binary_20",
    ])
    links.add_causes_effects("other_banks_delays_D_max_12", [
        "recoveries_D_rel_net_assets", "recoveries_D_rel_revenue_cur_mean_kvartal",
    ])

    # --- 6. Ограничения ФНС -> картотека ---
    links.add_causes_effects("share_claim_6", ["share_claim_12", "count_cart_2_db_rel_prev_1"])
    links.add_causes_effects("share_claim_12", [
        "count_cart_db_rel_prev_1", "has_cart_db_max_12",
    ])

    # --- 7. Входящие потоки (K) — источники ликвидности ---
    links.add_causes_effects(
        ["zaimi_K_rel_prev_1", "subsidies_K_rel_prev_1",
         "dividends_K_rel_prev_1", "returns_K_rel_prev_1"],
        ["cash_flow_balance_rel_diff_mean_3", "cash_flow_balance_rel_diff_mean_6"],
    )

    # --- 8. Займы / контрагенты ---
    links.add_causes_effects("zaimi_K_rel_prev_1", ["zaimi_K_to_short_liab", "zaimi_D_rel_prev_1"])
    links.add_causes_effects("counterparties_quantity", [
        "clear_turnover_share_rel_appg_mean_6", "dynamic_oborot_act",
    ])

    # --- 9. Сегмент ФЖН ---
    links.add_causes_effects("is_fzn_risk_segm", [
        "plan_dev_sum_sell_total_3", "rent_D_rel_mean_6",
    ])

    return links


def build_transactions_cross_module_links() -> CausalLinks:
    """Связи transactions ↔ finance / credit_history.

    Returns:
        CausalLinks: кэш/ЕКС/просрочка/прибыль → потоки и картотека.
    """
    links = CausalLinks()
    links.add_causes_effects(
        ["cash_curr_year", "var01_cash_to_asset1"],
        ["cash_flow_balance_rel_diff_mean_3", "share_claim_12"],
    )
    links.add_causes_effects(
        ["penalties_D_sum_3_rel_cash", "salary_D_sum_3_rel_debt", "rent_D_sum_3_rel_debt",
         "perechisl_fl_D_sum_3_rel_debt", "perevod_sobstven_D_sum_3_rel_debt"],
        ["penalties_D_rel_revenue_cur", "perechisl_fl_D_rel_mean_6", "rent_D_rel_prev_1"],
    )
    links.add_causes_effects(
        "clear_turnover_sum_3_rel_debt",
        ["clear_turnover_rel_mean_12", "plan_dev_clear_sum_6"],
    )
    links.add_causes_effects(
        ["cnt_fact_oper", "days_of_delay_sum_sum_6"],
        ["other_banks_delays_D_max_3", "count_cart_db_rel_prev_1"],
    )
    links.add_causes_effects(
        "profit_b_tax",
        ["dividends_D_sum_12_rel_profit_ltm", "dividends_D_rel_prev_1"],
    )
    links.add_causes_effects("base3_plan_oper_6", [
        "plan_dev_sum_sell_total_6", "plan_dev_clear_sum_6",
    ])
    return links


def build_transactions_spec(
    n_estimators: int = 120,
    max_depth: int = 4,
    random_state: int = 404,
) -> BaseModelSpec:
    """Спецификация XGB первого уровня для домена «transactions».

    Args:
        n_estimators (int): число деревьев.
        max_depth (int): глубина дерева.
        random_state (int): seed фабрики.

    Returns:
        BaseModelSpec: ``score_name=score_transactions``,
        ``features=TRANSACTIONS_MODEL_FEATURES``.
    """
    import xgboost as xgb

    return BaseModelSpec(
        score_name="score_transactions",
        domain="transactions",
        features=list(TRANSACTIONS_MODEL_FEATURES),
        factory=lambda: xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.85,
            eval_metric="logloss",
            random_state=random_state,
        ),
    )


def transactions_catalog_dataframe():
    """Таблица каталога transactions для отчёта / ноутбука.

    Returns:
        pandas.DataFrame: группа, семантический кластер, признак,
        описание, флаг ``в_модели``.
    """
    import pandas as pd

    rows = []
    for group, feats in TRANSACTIONS_CATALOG.items():
        for name, desc in feats.items():
            cluster = next(
                (c for c, fs in TRANSACTIONS_CLUSTERS.items() if name in fs),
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
