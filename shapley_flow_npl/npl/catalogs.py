"""Каталоги признаков шести доменов NPL-стекинга.

522 уникальные колонки + 6 доменных скоров + score_meta + цель = 530
узлов Shapley Flow. ``is_fzn_risk_segm`` общий для пяти модулей:
один узел графа, пять скоркарт.
"""

from typing import Any, Dict, List, Optional, Set, Tuple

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


def _windows(base: str, aggs=("sum", "max", "cnt")) -> List[str]:
    """Оконные агрегаты ``{base}_{agg}_{w}`` для окон 3/6/12."""
    return [f"{base}_{agg}_{w}" for agg in aggs for w in WINDOWS]


def _seq(prefix: str, n: int, width: int = 3) -> List[str]:
    """Последовательные имена ``{prefix}_{i}`` с фиксированной шириной номера."""
    return [f"{prefix}_{i:0{width}d}" for i in range(1, n + 1)]


def _trim(names: List[str], n: int, pinned: Optional[List[str]] = None) -> List[str]:
    """Обрезать список до ``n`` имён, сохранив ``pinned`` в начале без дублей."""
    pinned = pinned or []
    out: List[str] = []
    seen: Set[str] = set()
    for name in list(pinned) + list(names):
        if name not in seen:
            seen.add(name)
            out.append(name)
    if len(out) > n:
        keep = [x for x in out if x in pinned]
        rest = [x for x in out if x not in pinned]
        out = keep + rest[: n - len(keep)]
    return out[:n]


def _credit_history() -> List[str]:
    """Признаки кредитной истории / БКИ (без shared-риска)."""
    named = [
        "cnt_fact_oper",
        "days_of_delay",
        "restr_max",
        "restr_cnt",
        "overdue_amt",
        "overdue_cnt",
        "inquiry",
        "fact_oper_amt",
        "stage_code_1",
        "stage_code_2",
        "stage_code_3",
        "current_overdue_days",
        "current_overdue_amt",
        "open_credit_cnt",
        "closed_credit_cnt",
        "credit_limit",
        "utilization",
        "worst_status",
        "inquiry_cnt",
        "npl_hist_flag",
        "restr_flag",
        "paidmoney_hist_share",
    ]
    windowed = []
    for base in [
        "days_of_delay",
        "stage_code_1",
        "stage_code_2",
        "restr_max",
        "restr_cnt",
        "overdue_amt",
        "overdue_cnt",
        "inquiry",
        "fact_oper_amt",
    ]:
        windowed.extend(_windows(base))
    # days_of_delay_sum_sum_6 is the name recovered from the prior run
    extra = [
        "days_of_delay_sum_sum_6",
        "stage_code_1_sum_6",
        "restr_max_3",
        "restr_max_12",
        "overdue_amt_sum_6",
    ]
    out = []
    seen = set()
    for name in named + windowed + extra:
        if name not in seen:
            seen.add(name)
            out.append(name)
    i = 1
    while len(out) < 97:
        cand = f"ch_aux_{i:03d}"
        if cand not in seen:
            out.append(cand)
            seen.add(cand)
        i += 1
    return _trim(out, 97, extra + ["cnt_fact_oper", "stage_code_1"])


def _transactions() -> List[str]:
    """Транзакционный профиль: стоки оборота, окна, sink-отношения."""
    stocks = (
        _seq("txn_stock", 46)
        + [
            "payment_in_stock",
            "payment_out_stock",
            "cash_in_stock",
            "cash_out_stock",
            "tax_pay_stock",
            "payroll_stock",
            "transfer_in_stock",
            "transfer_out_stock",
        ]
    )
    windowed = []
    for stock in stocks[:40]:
        windowed.extend([f"{stock}_w{w}" for w in WINDOWS])
    sinks = [
        "paidmoney_rel_ssud_zad_rub",
        "txn_cnt_sum_3",
        "cash_gap_ratio",
        "payment_coverage_ratio",
        "turnover_stability",
    ]
    out = []
    seen = set()
    for name in stocks + windowed + sinks:
        if name not in seen:
            seen.add(name)
            out.append(name)
    i = 1
    while len(out) < 181:
        cand = f"txn_aux_{i:03d}"
        if cand not in seen:
            out.append(cand)
            seen.add(cand)
        i += 1
    return out[:181]


def _finance() -> List[str]:
    """Финансовый блок: отчётность, рычаг, покрытие, окна."""
    named = [
        "prvsn_rate_1",
        "prvsn_rate",
        "revenue_yoy",
        "ebitda_margin",
        "revenue",
        "cogs",
        "ebitda",
        "net_profit",
        "total_assets",
        "equity",
        "debt",
        "cash",
        "ar",
        "ap",
        "inventory",
        "interest_exp",
        "tax_exp",
        "capex",
        "wc_cycle",
        "current_ratio",
        "quick_ratio",
        "dscr",
        "leverage",
        "roa",
        "roe",
    ]
    windowed = []
    for base in ["prvsn_rate", "revenue", "ebitda", "debt", "cash", "ar", "ap"]:
        windowed.extend(_windows(base, aggs=("sum", "avg")))
    out = []
    seen = set()
    for name in named + windowed:
        if name not in seen:
            seen.add(name)
            out.append(name)
    i = 1
    while len(out) < 116:
        cand = f"fin_aux_{i:03d}"
        if cand not in seen:
            out.append(cand)
            seen.add(cand)
        i += 1
    return out[:116]


def _claims() -> List[str]:
    """Претензии / суды / ФССП."""
    named = [
        "claims_amt_open",
        "claims_cnt_open",
        "claims_amt_closed",
        "claims_cnt_closed",
        "claims_won_share",
        "bailiff_amt",
        "court_risk_flag",
        "claim_age_max",
        "claim_age_avg",
        "plaintiff_cnt",
    ]
    windowed = _windows("claims_amt") + _windows("claims_cnt", aggs=("sum",))
    out = []
    seen = set()
    for name in named + windowed:
        if name not in seen:
            seen.add(name)
            out.append(name)
    i = 1
    while len(out) < 39:
        cand = f"clm_aux_{i:03d}"
        if cand not in seen:
            out.append(cand)
            seen.add(cand)
        i += 1
    return out[:39]


def _client_environment() -> List[str]:
    """Окружение клиента: зона, регион, группа, флаги адреса."""
    named = [
        "zone",
        "region_code",
        "related_co_cnt",
        "group_revenue",
        "group_debt",
        "owner_change_flag",
        "mass_addr_flag",
        "tax_arrears_flag",
        "employee_cnt",
        "age_company",
        "okved_risk",
        "affiliated_npl_cnt",
    ]
    out = list(named)
    seen = set(named)
    i = 1
    while len(out) < 60:
        cand = f"env_aux_{i:03d}"
        if cand not in seen:
            out.append(cand)
            seen.add(cand)
        i += 1
    return out[:60]


def _project_rp() -> List[str]:
    """Проект / эскроу / риск застройщика (без shared-риска)."""
    named = [
        "escrow_fact_dev_plan",
        "insufficient_dog_cnt_3",
        "insufficient_dog_cnt_6",
        "insufficient_dog_cnt_12",
        "escrow_cover_ratio",
        "construction_stage",
        "sales_pace",
        "unsold_share",
        "rp_delay_days",
        "permit_risk",
        "fund_gap",
        "dev_plan_fact",
    ]
    assert len(named) == 12
    return named


def module_features() -> Dict[str, List[str]]:
    """Словарь ``домен -> колонки`` с проверкой длин и драйверов."""
    feats = {
        "credit_history": _credit_history() + [SHARED_RISK],
        "transactions": _transactions() + [SHARED_RISK],
        "finance": _finance() + [SHARED_RISK],
        "claims": _claims() + [SHARED_RISK],
        "client_environment": _client_environment() + [SHARED_RISK],
        "project_rp": _project_rp(),
    }
    expected = {
        "credit_history": 98,
        "transactions": 182,
        "finance": 117,
        "claims": 40,
        "client_environment": 61,
        "project_rp": 12,
    }
    for name, n in expected.items():
        if len(feats[name]) != n:
            raise AssertionError(f"{name}: {len(feats[name])} != {n}")
        if len(set(feats[name])) != n:
            raise AssertionError(f"{name} has duplicate columns")
    missing = [d for d in DRIVERS if d not in set(all_unique(feats))]
    if missing:
        raise AssertionError(f"drivers missing from catalogs: {missing}")
    return feats


def all_unique(feats: Dict[str, List[str]]) -> List[str]:
    """Уникальные колонки в порядке ``DOMAIN_ORDER`` (без pad до 522)."""
    seen: Set[str] = set()
    ordered: List[str] = []
    for domain in DOMAIN_ORDER:
        for col in feats[domain]:
            if col not in seen:
                seen.add(col)
                ordered.append(col)
    return ordered


def all_feature_names() -> List[str]:
    """Ровно 522 имени: доменные фичи плюс ``pad_feat_*``."""
    seen: Set[str] = set()
    ordered: List[str] = []
    for domain in DOMAIN_ORDER:
        for col in module_features()[domain]:
            if col not in seen:
                seen.add(col)
                ordered.append(col)
    # pad unique set to 522 (7 scores + target make 530 SF nodes)
    i = 1
    while len(ordered) < 522:
        cand = f"pad_feat_{i:03d}"
        if cand not in seen:
            ordered.append(cand)
            seen.add(cand)
        i += 1
    return ordered[:522]


def score_name(domain: str) -> str:
    """Имя доменного скора: ``score_{domain}``."""
    return f"score_{domain}"


def score_names() -> List[str]:
    """Шесть имён доменных скоров в порядке ``DOMAIN_ORDER``."""
    return [score_name(d) for d in DOMAIN_ORDER]


def target_name() -> str:
    """Имя цели: ``NPL_5+``."""
    return "NPL_5+"


DRIVERS = [
    # credit_history (5)
    "cnt_fact_oper",
    "days_of_delay_sum_sum_6",
    "stage_code_1",
    "restr_max_3",
    "overdue_amt_sum_6",
    # transactions (3)
    "paidmoney_rel_ssud_zad_rub",
    "txn_cnt_sum_3",
    "cash_gap_ratio",
    # finance (3)
    "prvsn_rate_1",
    "revenue_yoy",
    "ebitda_margin",
    # claims (1)
    "claims_amt_open",
    # project_rp (1)
    "escrow_fact_dev_plan",
    # client_environment (1)
    "is_fzn_risk_segm",
    # meta (1) — used by the meta-model, not a domain XGB column only
    "zone",
]


SOURCE_DRIVERS = {"cnt_fact_oper", "stage_code_1", "is_fzn_risk_segm", "zone", "prvsn_rate_1"}
SINK_DRIVERS = {"paidmoney_rel_ssud_zad_rub", "escrow_fact_dev_plan"}


def driver_module() -> Dict[str, str]:
    """Карта ground-truth драйвера на домен (для recovery)."""
    feats = module_features()
    mapping = {}
    for domain, cols in feats.items():
        for col in cols:
            if col in DRIVERS:
                mapping.setdefault(col, domain)
    mapping["zone"] = "client_environment"
    mapping["is_fzn_risk_segm"] = "client_environment"
    return mapping
