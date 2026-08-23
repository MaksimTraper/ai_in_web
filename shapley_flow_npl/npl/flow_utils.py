"""Сборка stacking-графа и плоский рейтинг по credit(признак -> score).

``|credit(f -> score_*)|`` уже в шкале ΔP(NPL). Не умножать
credit(f->score) на credit(score->target). ASV — только источники.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from flow import (  # noqa: E402
    CausalLinks,
    Graph,
    GraphExplainer,
    Node,
)

from npl.catalogs import DOMAIN_ORDER, all_feature_names, score_name, target_name
from npl.causal import causal_edges
from npl.stacking import StackingResult, create_booster_f
from npl_modules.meta import SCORE_TO_PRED_PREFIX


def count_sources(graph):
    # type: (Graph) -> int
    """Число узлов-источников: у них нет родителей (``args`` пустой).

    Parameters
    ----------
    graph : Graph
        Собранный stacking-граф Shapley Flow.

    Returns
    -------
    int
        Сколько сырых фичей / экзогенных узлов стоит в начале DAG.
    """
    return sum(1 for n in graph.nodes if not getattr(n, "args", None))


def frankenstein_split(X, n_fg, drop_cols=None):
    # type: (pd.DataFrame, int, Optional[List[str]]) -> Tuple[pd.DataFrame, pd.DataFrame]
    """Фон — одна строка медиан («Франкенштейн»), факт — первые ``n_fg`` клиентов.

    Фон не кластеризуем: одна медианная строка, как в отчёте Shapley Flow.

    Parameters
    ----------
    X : DataFrame
        Матрица с фичами и score_* (без обязательной цели).
    n_fg : int
        Сколько первых строк взять как foreground.
    drop_cols : list of str or None
        Колонки, которые нельзя подавать в explainer (цель, score_meta).

    Returns
    -------
    bg, fg : DataFrame, DataFrame
        Фон (1×p) и факт (n_fg×p) с одинаковым набором колонок.
    """
    drop_cols = list(drop_cols or [])
    feat_cols = [c for c in X.columns if c not in drop_cols]
    bg = pd.DataFrame([X[feat_cols].median(numeric_only=True).to_dict()])
    fg = X.iloc[:n_fg][feat_cols].reset_index(drop=True)
    return bg, fg


def enrich_with_scores(X: pd.DataFrame, stacking: StackingResult) -> pd.DataFrame:
    """Добавить колонки ``score_*`` и horizon-pred из npl_modules.

    Parameters
    ----------
    X : DataFrame
        Сырые (или уже обогащённые) признаки клиента.
    stacking : StackingResult
        Обученный стекинг: по ``specs`` считаем недостающие ``score_*``.

    Returns
    -------
    DataFrame
        Копия ``X`` плюс score_*, pred_{0-90,90-180} и zone-агрегаты.
    """
    out = X.copy()
    for spec in stacking.specs:
        col = score_name(spec.domain)
        if col not in out.columns:
            out[col] = spec.predict(out)
        prefix = SCORE_TO_PRED_PREFIX.get(col)
        if prefix:
            out[prefix + "_0-90"] = out[col]
            out[prefix + "_90-180"] = out[col]
    if "zone" in out.columns:
        if "zone_max_3" not in out.columns:
            out["zone_max_3"] = out["zone"]
        if "is_green_zone_mean_3" not in out.columns:
            out["is_green_zone_mean_3"] = 1.0 - out["zone"]
        if "is_red_zone_mean_3" not in out.columns:
            out["is_red_zone_mean_3"] = out["zone"]
    return out


def build_stacking_graph(X: pd.DataFrame, stacking: StackingResult) -> Graph:
    """Собрать DAG: сырые фичи → ``score_d`` → ``score_meta`` → ``NPL_5+``.

    Структурные рёбра — ``causal_edges()`` (линейные ``f`` доучивает
    ``fit_missing_links``). Рёбра в скоры — XGB. После дообучения
    ``f`` скоров и цели **возвращаем** на бустер/identity, иначе линейка
    затрёт боевую модель.

    Parameters
    ----------
    X : DataFrame
        Признаки плюс ``score_*`` (после ``enrich_with_scores``).
    stacking : StackingResult
        Full-fit бустеры доменов и меты.

    Returns
    -------
    Graph
        Вендорский граф Shapley Flow (~530 узлов на полном каталоге).
    """
    feature_names = all_feature_names()
    nodes = [Node(name) for name in feature_names]
    have = set(feature_names)
    score_nodes = {}
    for spec in stacking.specs:
        n = Node(score_name(spec.domain), f=create_booster_f(spec.features, spec.booster),
                 args=[])
        score_nodes[spec.domain] = n
        nodes.append(n)
        have.add(score_name(spec.domain))

    def _identity(s):
        # type: (Any) -> np.ndarray
        """Тождество: ``score_meta`` → цель ``NPL_5+`` без лишней трансформации."""
        return np.asarray(s).reshape(-1)

    meta_node = Node(
        "score_meta",
        f=create_booster_f(stacking.meta_features, stacking.meta_booster),
        args=[],
    )
    nodes.append(meta_node)
    have.add("score_meta")
    target = Node(target_name(), f=_identity, args=[], is_target_node=True)
    nodes.append(target)
    have.add(target_name())

    for src, dst in causal_edges():
        for name in (src, dst):
            if name not in have:
                nodes.append(Node(name))
                have.add(name)

    graph = Graph(nodes)

    links = CausalLinks()
    for src, dst in causal_edges():
        links.add_causes_effects([src], [dst])

    for spec in stacking.specs:
        links.add_causes_effects(spec.features, [score_name(spec.domain)],
                                 models=[create_booster_f(spec.features, spec.booster)])

    links.add_causes_effects(
        stacking.meta_features,
        ["score_meta"],
        models=[create_booster_f(stacking.meta_features, stacking.meta_booster)],
    )
    links.add_causes_effects(["score_meta"], [target_name()], models=[_identity])
    graph.add_links(links)

    name2node = {n.name: n for n in graph.nodes}
    for spec in stacking.specs:
        name2node[score_name(spec.domain)].f = create_booster_f(spec.features, spec.booster)
    name2node["score_meta"].f = create_booster_f(stacking.meta_features, stacking.meta_booster)
    name2node[target_name()].f = _identity

    # В X должны быть и L1, и score_*/pred_*: иначе линейка не видит родителей
    # горизонтов (score_transactions → transactions_pred_0-90 и т.п.).
    node_cols = [n.name for n in graph.nodes if n.name in X.columns]
    graph.fit_missing_links(X[node_cols], method="linear")
    for spec in stacking.specs:
        name2node[score_name(spec.domain)].f = create_booster_f(spec.features, spec.booster)
    name2node["score_meta"].f = create_booster_f(stacking.meta_features, stacking.meta_booster)
    name2node[target_name()].f = _identity
    return graph


def explain_stacking(graph: Graph, bg: pd.DataFrame, fg: pd.DataFrame,
                     nruns: int = 8, silent: bool = False):
    """Shapley Flow: фон ``bg``, факт ``fg`` → объект ``CreditFlow``.

    Parameters
    ----------
    graph : Graph
        Результат ``build_stacking_graph``.
    bg, fg : DataFrame
        Фон (обычно одна медианная строка) и клиенты к объяснению.
    nruns : int
        Число случайных порядков (timeline) алгоритма.
    silent : bool
        Приглушить прогресс вендора.

    Returns
    -------
    CreditFlow
        Кредит на рёбрах: ``cf.edge_credit[src][dst]``.
    """
    cols = [n.name for n in graph.nodes if not n.is_target_node and not n.is_noise_node]
    # GraphExplainer requires matching columns; keep only observed columns in bg/fg
    use = [c for c in bg.columns if c in cols]
    explainer = GraphExplainer(graph, bg[use], nruns=nruns, silent=silent)
    return explainer.shap_values(fg[use])


def _mean_credit(val, idx: int):
    """Скаляр кредита клиента ``idx`` (или среднее, если idx < 0)."""
    arr = np.asarray(val)
    if arr.ndim == 0:
        return float(arr)
    if idx < 0:
        return float(arr.mean())
    if arr.ndim == 1:
        return float(arr[idx] if idx < arr.shape[0] else arr.mean())
    return float(arr[idx].mean()) if idx < arr.shape[0] else float(arr.mean())


def edge_credit_table(cf, idx: int = 0) -> pd.DataFrame:
    """Все рёбра ``CreditFlow`` как таблица ``src, dst, credit``.

    Parameters
    ----------
    cf : CreditFlow
        Результат ``explain_stacking``.
    idx : int
        Индекс клиента; ``-1`` — среднее по foreground.
    """
    rows = []
    for src, dests in cf.edge_credit.items():
        for dst, val in dests.items():
            rows.append({
                "src": src.name if hasattr(src, "name") else str(src),
                "dst": dst.name if hasattr(dst, "name") else str(dst),
                "credit": _mean_credit(val, idx),
            })
    return pd.DataFrame(rows)


def sf_ranking_table(cf, stacking: StackingResult, idx: int = 0,
                     include_asv: bool = True) -> pd.DataFrame:
    """Плоский рейтинг по ``|credit(feature → score_d)|``.

    Это основной отчёт: величина уже в шкале ΔP(NPL). Не умножать на
    ``credit(score → target)``. Shared-колонка (``is_fzn_risk_segm``)
    может дать несколько строк — по доменам; для recall потом
    ``drop_duplicates('feature')``.

    Parameters
    ----------
    cf : CreditFlow
    stacking : StackingResult
        Берём ``specs``: какие фичи входят в какой ``score_*``.
    idx : int
        Клиент; ``-1`` — среднее.
    include_asv : bool
        Добавить колонку ASV того же прогона (справочно).

    Returns
    -------
    DataFrame
        Сортировка по ``abs_credit`` убыв.
    """
    name2node = {n.name: n for n in cf.graph.nodes}
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    for src, dests in cf.edge_credit.items():
        for dst in dests:
            incoming[dst.name].append(src.name)
            outgoing[src.name].append(dst.name)

    asv = {}
    if include_asv:
        raw = cf.get_asv_edge_credit(idx=idx, aggregate=True)
        for src, dests in raw.items():
            sname = src.name if hasattr(src, "name") else str(src)
            asv[sname] = float(sum(np.asarray(v).mean() if np.ndim(v) else float(v)
                                   for v in dests.values()))

    rows = []
    for spec in stacking.specs:
        score = score_name(spec.domain)
        score_node = name2node[score]
        for feat in spec.features:
            src_node = name2node.get(feat)
            if src_node is None:
                continue
            val = cf.edge_credit.get(src_node, {}).get(score_node, 0)
            credit = _mean_credit(val, idx)
            role = "source" if src_node.args == [] else "intermediate"
            rows.append({
                "feature": feat,
                "domain": spec.domain,
                "credit_to_score": credit,
                "abs_credit": abs(credit),
                "role": role,
                "incoming_from": ", ".join(incoming.get(feat, [])[:6]),
                "outgoing_to": ", ".join(outgoing.get(feat, [])[:6]),
                "asv": asv.get(feat, 0.0),
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values("abs_credit", ascending=False).reset_index(drop=True)


def asv_ranking_table(cf, idx: int = 0) -> pd.DataFrame:
    """ASV того же прогона Shapley Flow: ненулевой кредит только у источников.

    Стоки и промежуточные узлы в ASV получают 0 — это не баг, а свёртка
    потока на корни DAG. Не использовать как основной отчёт NPL.

    Parameters
    ----------
    cf : CreditFlow
    idx : int
        Клиент; вендор агрегирует ``get_asv_edge_credit``.
    """
    raw = cf.get_asv_edge_credit(idx=idx, aggregate=False)
    name2node = {n.name: n for n in cf.graph.nodes}
    rows = []
    for src, dests in raw.items():
        name = src.name if hasattr(src, "name") else str(src)
        if getattr(src, "is_noise_node", False) or name.endswith(" noise"):
            continue
        if name.startswith("score_"):
            continue
        credit = 0.0
        for val in dests.values():
            arr = np.asarray(val)
            credit += float(arr.mean()) if arr.ndim else float(arr)
        node = name2node.get(name)
        n_args = len(node.args) if node is not None else 0
        rows.append({
            "feature": name,
            "credit": credit,
            "abs_credit": abs(credit),
            "role": "source" if n_args == 0 else "non_source",
        })
    # sources with no flow still belong in the ranking as 0
    present = {r["feature"] for r in rows}
    for node in cf.graph.nodes:
        if node.is_noise_node or node.is_target_node or node.name.startswith("score_"):
            continue
        if node.name in present:
            continue
        rows.append({
            "feature": node.name,
            "credit": 0.0,
            "abs_credit": 0.0,
            "role": "source" if len(node.args) == 0 else "intermediate",
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values("abs_credit", ascending=False).reset_index(drop=True)


def sf_credit_matrix(cf, stacking: StackingResult, n_fg: int) -> Tuple[List[str], np.ndarray]:
    """Матрица SF shape ``(n_clients, n_features)``.

    У shared-признака, который входит в несколько доменов, оставляем
    значение с большим ``|credit|``.

    Returns
    -------
    features, mat : list of str, ndarray
    """
    name2node = {n.name: n for n in cf.graph.nodes}
    acc: Dict[str, np.ndarray] = {}
    for spec in stacking.specs:
        score_node = name2node[score_name(spec.domain)]
        for feat in spec.features:
            src = name2node.get(feat)
            if src is None:
                continue
            raw = cf.edge_credit.get(src, {}).get(score_node, 0)
            vec = np.asarray(raw, dtype=float).reshape(-1)
            if vec.size == 1:
                vec = np.repeat(vec, n_fg)
            elif vec.size != n_fg:
                vec = np.resize(vec, n_fg)
            if feat not in acc:
                acc[feat] = vec
            else:
                acc[feat] = np.where(np.abs(vec) >= np.abs(acc[feat]), vec, acc[feat])
    features = list(acc)
    mat = np.stack([acc[f] for f in features], axis=1)
    return features, mat


def asv_credit_matrix(cf, n_fg: int) -> Tuple[List[str], np.ndarray]:
    """Матрица ASV ``(n_clients, n_features)``; не-источники — нули."""
    raw = cf.get_asv_edge_credit(idx=-1, aggregate=False)
    acc: Dict[str, np.ndarray] = {}
    zeros = np.zeros(n_fg)
    for src, dests in raw.items():
        name = src.name if hasattr(src, "name") else str(src)
        if getattr(src, "is_noise_node", False) or name.endswith(" noise"):
            continue
        if name.startswith("score_") or getattr(src, "is_target_node", False):
            continue
        credit = zeros.copy()
        for val in dests.values():
            vec = np.asarray(val, dtype=float).reshape(-1)
            if vec.size == 1:
                vec = np.repeat(vec, n_fg)
            elif vec.size != n_fg:
                vec = np.resize(vec, n_fg)
            credit = credit + vec
        acc[name] = credit
    for node in cf.graph.nodes:
        if node.is_noise_node or node.is_target_node or node.name.startswith("score_"):
            continue
        acc.setdefault(node.name, zeros.copy())
    features = list(acc)
    mat = np.stack([acc[f] for f in features], axis=1)
    return features, mat


def domain_credit_matrix(cf, stacking: StackingResult, n_fg: int) -> Tuple[List[str], np.ndarray]:
    """Кредит доменов: ``credit(score_d → score_meta)``, shape ``(n, n_domains)``."""
    name2node = {n.name: n for n in cf.graph.nodes}
    meta = name2node["score_meta"]
    domains, cols = [], []
    for spec in stacking.specs:
        score = name2node[score_name(spec.domain)]
        raw = cf.edge_credit.get(score, {}).get(meta, 0)
        vec = np.asarray(raw, dtype=float).reshape(-1)
        if vec.size == 1:
            vec = np.repeat(vec, n_fg)
        elif vec.size != n_fg:
            vec = np.resize(vec, n_fg)
        domains.append(spec.domain)
        cols.append(vec)
    return domains, np.stack(cols, axis=1)


def path_edges_table(cf, idx: int = 0, min_abs: float = 1e-8) -> pd.DataFrame:
    """Кредиты на структурных рёбрах (не входящих в ``score_*`` / цель).

    Parameters
    ----------
    min_abs : float
        Порог ``|credit|``; мелочь отсекаем.
    """
    tbl = edge_credit_table(cf, idx=idx)
    scores = {score_name(d) for d in DOMAIN_ORDER}
    mask = (~tbl["src"].isin(scores)) & (~tbl["dst"].isin(scores)) & (tbl["dst"] != target_name())
    out = tbl.loc[mask].copy()
    out["abs_credit"] = out["credit"].abs()
    return out.loc[out["abs_credit"] >= min_abs].sort_values("abs_credit", ascending=False)


def summarize_stacking_credits(cf, stacking: StackingResult, idx: int = 0) -> pd.DataFrame:
    """По доменам: ``credit(score→meta)``, сумма ``f→score`` и зазор.

    Conservation: ``sum_feature_to_score`` ≈ ``credit_score_to_target``.
    """
    name2node = {n.name: n for n in cf.graph.nodes}
    meta = name2node["score_meta"]
    rows = []
    for spec in stacking.specs:
        score = name2node[score_name(spec.domain)]
        cred_st = _mean_credit(cf.edge_credit.get(score, {}).get(meta, 0), idx)
        feat_sum = 0.0
        for feat in spec.features:
            src = name2node[feat]
            feat_sum += _mean_credit(cf.edge_credit.get(src, {}).get(score, 0), idx)
        rows.append({
            "domain": spec.domain,
            "credit_score_to_target": cred_st,
            "sum_feature_to_score": feat_sum,
            "conservation_gap": feat_sum - cred_st,
        })
    return pd.DataFrame(rows)


def conservation_errors(cf, stacking: StackingResult, fg: pd.DataFrame,
                        bg: pd.DataFrame, idx: int = 0) -> dict:
    """Проверка сохранения: Δpred ≈ credit(meta→цель) ≈ сумма входов меты.

    Returns
    -------
    dict
        ``pred_fg``, ``pred_bg``, ``delta``, ``credit_meta_to_target``,
        ``sum_score_to_meta``, зазоры ``gap_delta`` / ``gap_meta``,
        ``max_feat_score_gap``.
    """
    name2node = {n.name: n for n in cf.graph.nodes}
    target = name2node[target_name()]
    meta = name2node["score_meta"]
    pred_fg = float(np.asarray(target.target).ravel()[idx])
    pred_bg = float(np.asarray(target.baseline).ravel()[idx] if np.ndim(target.baseline)
                    else target.baseline)
    cred_meta = _mean_credit(cf.edge_credit.get(meta, {}).get(target, 0), idx)
    score_sum = 0.0
    feat_gaps = []
    for spec in stacking.specs:
        score = name2node[score_name(spec.domain)]
        cred_st = _mean_credit(cf.edge_credit.get(score, {}).get(meta, 0), idx)
        score_sum += cred_st
        feat_sum = sum(
            _mean_credit(cf.edge_credit.get(name2node[f], {}).get(score, 0), idx)
            for f in spec.features
        )
        incoming = 0.0
        for src, dests in cf.edge_credit.items():
            if score in dests:
                incoming += _mean_credit(dests[score], idx)
        feat_gaps.append(abs(incoming - cred_st))
    extra = 0.0
    for feat in stacking.meta_features:
        if feat.startswith("score_"):
            continue
        node = name2node.get(feat)
        if node is not None:
            extra += _mean_credit(cf.edge_credit.get(node, {}).get(meta, 0), idx)
    delta = pred_fg - pred_bg
    return {
        "pred_fg": pred_fg,
        "pred_bg": pred_bg,
        "delta": delta,
        "credit_meta_to_target": cred_meta,
        "sum_score_to_meta": score_sum + extra,
        "gap_delta": cred_meta - delta,
        "gap_meta": (score_sum + extra) - cred_meta,
        "max_feat_score_gap": max(feat_gaps) if feat_gaps else 0.0,
    }


count_sources = count_sources
frankenstein_split = frankenstein_split
enrich_with_scores = enrich_with_scores
build_stacking_graph = build_stacking_graph
explain_stacking = explain_stacking
sf_ranking_table = sf_ranking_table
asv_ranking_table = asv_ranking_table
sf_credit_matrix = sf_credit_matrix
asv_credit_matrix = asv_credit_matrix
domain_credit_matrix = domain_credit_matrix
path_edges_table = path_edges_table
summarize_stacking_credits = summarize_stacking_credits
conservation_errors = conservation_errors
# Имена, которые раньше были определены inline в ноутбуке.
flat_ranking_inline = sf_ranking_table
_mean_credit = _mean_credit
