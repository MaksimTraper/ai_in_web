"""Экспертный DAG: стоки питают окна, рёбер из длинного окна в короткое нет."""

from typing import Any, Dict, List, Optional, Set, Tuple
from collections import defaultdict, deque

from npl.catalogs import (
    SHARED_RISK,
    module_features,
    all_feature_names,
)


def _window_parent(name: str) -> Optional[str]:
    """Родитель окна: ``x_sum_6`` -> ``x``. Если имя не оконное — None."""
    for suffix in ("_w12", "_w6", "_w3"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    for agg in ("_sum_12", "_sum_6", "_sum_3",
                "_max_12", "_max_6", "_max_3",
                "_cnt_12", "_cnt_6", "_cnt_3",
                "_avg_12", "_avg_6", "_avg_3"):
        if name.endswith(agg):
            return name[: -len(agg)]
    for w in (12, 6, 3):
        token = f"_{w}"
        if name.endswith(token) and not name[-len(token) - 1 :].startswith("_w"):
            return name[: -len(token)]
    return None


def causal_edges() -> List[Tuple[str, str]]:
    """Рёбра parent -> child. Время только вперёд (3 -> 6 -> 12)."""
    feats = module_features()
    all_cols = set(all_feature_names())
    edges: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()

    def add(src: str, dst: str) -> None:
        if src == dst:
            return
        if src not in all_cols or dst not in all_cols:
            return
        key = (src, dst)
        if key in seen:
            return
        seen.add(key)
        edges.append(key)

    for domain, cols in feats.items():
        for col in cols:
            parent = _window_parent(col)
            if parent and parent in all_cols:
                add(parent, col)

    # transactions: leftover stocks fan out to a few sinks
    txn = feats["transactions"]
    stocks = [c for c in txn if c.startswith("txn_stock_") or c.endswith("_stock")]
    for sink in ["paidmoney_rel_ssud_zad_rub", "cash_gap_ratio", "payment_coverage_ratio"]:
        for stock in stocks[:12]:
            add(stock, sink)
    add("payment_in_stock", "paidmoney_rel_ssud_zad_rub")
    add("payment_out_stock", "paidmoney_rel_ssud_zad_rub")

    # finance → project
    for src in ["revenue", "debt", "cash", "prvsn_rate_1", "ebitda_margin"]:
        add(src, "escrow_fact_dev_plan")
        add(src, "fund_gap")
    add("escrow_fact_dev_plan", "escrow_cover_ratio")
    add("insufficient_dog_cnt_3", "insufficient_dog_cnt_6")
    add("insufficient_dog_cnt_6", "insufficient_dog_cnt_12")

    # credit → claims
    for src in ["days_of_delay_sum_sum_6", "overdue_amt_sum_6", "worst_status"]:
        add(src, "claims_amt_open")
        add(src, "court_risk_flag")

    # shared risk fans into several modules
    for dst in [
        "worst_status",
        "npl_hist_flag",
        "claims_amt_open",
        "okved_risk",
        "affiliated_npl_cnt",
        "prvsn_rate_1",
        "cash_gap_ratio",
    ]:
        add(SHARED_RISK, dst)

    add("zone", "okved_risk")
    add("zone", "region_code")
    add("cnt_fact_oper", "fact_oper_amt_sum_3")
    add("cnt_fact_oper", "days_of_delay_sum_sum_6")
    add("stage_code_1", "stage_code_1_sum_6")
    add("restr_flag", "restr_max_3")
    add("restr_max_3", "restr_max_12")  # longer window includes shorter, not reverse

    # pad features hang off shared risk so they are not all sources
    for col in all_feature_names():
        if col.startswith("pad_feat_"):
            add(SHARED_RISK, col)
        if col.startswith("ch_aux_"):
            add("cnt_fact_oper", col)
        if col.startswith("txn_aux_"):
            add("payment_in_stock", col)
        if col.startswith("fin_aux_"):
            add("revenue", col)
        if col.startswith("clm_aux_"):
            add("claims_amt_open", col)
        if col.startswith("env_aux_"):
            add("zone", col)

    return edges


def parents_map(edges: Optional[List[Tuple[str, str]]] = None) -> Dict[str, List[str]]:
    """Словарь ``ребёнок -> список родителей``; у источников пусто."""
    edges = edges or causal_edges()
    p: Dict[str, List[str]] = defaultdict(list)
    for src, dst in edges:
        if src not in p[dst]:
            p[dst].append(src)
    for col in all_feature_names():
        p.setdefault(col, [])
    return dict(p)


def is_dag(edges: Optional[List[Tuple[str, str]]] = None) -> bool:
    """Топoпроверка: нет циклов и покрыты все 522 фичи."""
    edges = edges or causal_edges()
    nodes = set(all_feature_names())
    indeg = {n: 0 for n in nodes}
    children = defaultdict(list)
    for s, d in edges:
        children[s].append(d)
        indeg[d] += 1
    q = deque([n for n, g in indeg.items() if g == 0])
    seen = 0
    while q:
        n = q.popleft()
        seen += 1
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                q.append(c)
    return seen == len(nodes)


def reverse_time_violations(edges: Optional[List[Tuple[str, str]]] = None) -> List[Tuple[str, str]]:
    """Рёбра с длинного окна на короткое того же base (должно быть [])."""
    edges = edges or causal_edges()
    bad = []
    order = {12: 2, 6: 1, 3: 0}

    def window_of(name: str) -> Optional[Tuple[str, int]]:
        for w in (12, 6, 3):
            for token in (f"_w{w}", f"_{w}"):
                if name.endswith(token):
                    return name[: -len(token)], w
        return None

    for s, d in edges:
        ws, wd = window_of(s), window_of(d)
        if ws and wd and ws[0] == wd[0] and order[ws[1]] > order[wd[1]]:
            bad.append((s, d))
    return bad
