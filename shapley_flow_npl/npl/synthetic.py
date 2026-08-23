"""Синтетика: признаки вдоль DAG, метка — логит 15 драйверов."""

from typing import Any, Dict, List, Optional, Set, Tuple
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from npl.catalogs import DRIVERS, SHARED_RISK, all_feature_names, target_name
from npl.causal import causal_edges, parents_map


DRIVER_WEIGHTS = {
    "cnt_fact_oper": 1.15,
    "days_of_delay_sum_sum_6": 1.05,
    "stage_code_1": 0.85,
    "restr_max_3": 0.70,
    "prvsn_rate_median": 0.80,
    "paidmoney_rel_ssud_zad_rub": 0.95,
    "dynamic_oborot_act": 0.55,
    "counterparties_quantity": 0.50,
    "debt_on_assets": 0.90,
    "proceeds_by_q_ltm_rel_prev_q_4": -0.65,
    "cash_curr_year": -0.55,
    "base1_otv": 0.60,
    "escrow_fact_dev_plan": 0.55,
    "is_fzn_risk_segm": 0.85,
    "zone": 0.50,
}


def _topo(cols: List[str], parents: Dict[str, List[str]]) -> List[str]:
    """Топологический порядок колонок по ``parents``; цикл — ошибка."""
    indeg = {c: 0 for c in cols}
    children = defaultdict(list)
    for child, pars in parents.items():
        for p in pars:
            children[p].append(child)
            indeg[child] += 1
    q = deque([c for c, g in indeg.items() if g == 0])
    order = []
    while q:
        n = q.popleft()
        order.append(n)
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                q.append(c)
    if len(order) != len(cols):
        raise RuntimeError("cycle while generating synthetic data")
    return order


def generate_dataset(n: int = 3000, seed: int = 7) -> Tuple[pd.DataFrame, dict]:
    """Таблица ``n`` клиентов вдоль экспертного DAG.

    Источники — шум / бинарные флаги; остальные — смесь родителей + шум.
    Цель ``NPL_5+`` из взвешенного логита 15 драйверов.

    Args:
        n (int): число строк.
        seed (int): seed генератора.

    Returns:
        X, meta: DataFrame с L1, zone и целью; dict с event_rate / n_edges.
    """
    rng = np.random.default_rng(seed)
    cols = all_feature_names()
    parents = parents_map()
    order = _topo(cols, parents)
    data = {}

    binary = {SHARED_RISK, "npl_hist_flag", "restr_flag", "court_risk_flag",
              "owner_change_flag", "mass_addr_flag", "tax_arrears_flag",
              "permit_risk"}

    for col in order:
        pars = parents.get(col, [])
        if not pars:
            if col in binary or col == "zone":
                data[col] = rng.binomial(1, 0.22 if col == SHARED_RISK else 0.3, size=n).astype(float)
            else:
                data[col] = rng.normal(0, 1, size=n)
            continue
        stacked = np.vstack([data[p] for p in pars])
        w = np.linspace(0.35, 1.0, stacked.shape[0])
        w = w / w.sum()
        signal = w @ stacked
        scale = 0.45 if col in DRIVERS else 0.85
        data[col] = signal + scale * rng.normal(0, 1, size=n)
        if col in binary:
            data[col] = (data[col] > np.median(data[col])).astype(float)

    X = pd.DataFrame(data)[cols]
    # zone — вход meta-слоя npl_modules, не L1-фича
    X["zone"] = rng.binomial(1, 0.3, size=n).astype(float)
    X["zone_max_3"] = X["zone"]
    X["is_green_zone_mean_3"] = 1.0 - X["zone"]
    X["is_red_zone_mean_3"] = X["zone"]

    logit = np.full(n, -3.35)
    for name, weight in DRIVER_WEIGHTS.items():
        if name not in X.columns:
            continue
        z = (X[name] - X[name].mean()) / (X[name].std() + 1e-6)
        logit += weight * z
    logit += rng.normal(0, 0.35, size=n)
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p).astype(int)
    X[target_name()] = y

    meta = {
        "event_rate": float(y.mean()),
        "n": n,
        "seed": seed,
        "n_features": len(cols),
        "drivers": list(DRIVERS),
        "n_edges": len(causal_edges()),
    }
    return X, meta
