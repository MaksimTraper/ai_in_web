"""Экспертный DAG из ``npl_modules``: intra-module + cross-module + meta."""

from typing import Any, Dict, List, Optional, Set, Tuple  # noqa: F401
from collections import defaultdict, deque

from npl.catalogs import all_feature_names, meta_feature_names, score_names
from npl_modules import merge_all_causal_links


def _as_list(names):
    # type: (Any) -> List[str]
    """Нормализовать causes/effects к списку имён.

    ``CausalLinks.add_causes_effects`` принимает и строку, и список.
    """
    if names is None:
        return []
    if isinstance(names, (list, tuple)):
        return [str(x) for x in names]
    return [str(names)]


def _expand_links(links):
    # type: (Any) -> List[Tuple[str, str]]
    """Развернуть ``CausalLinks.items`` в уникальные пары (src, dst)."""
    edges = []  # type: List[Tuple[str, str]]
    seen = set()  # type: Set[Tuple[str, str]]
    items = getattr(links, "items", None) or []
    for triple in items:
        if len(triple) == 2:
            causes, effects = triple
        else:
            causes, effects = triple[0], triple[1]
        for src in _as_list(causes):
            for dst in _as_list(effects):
                if not src or not dst or src == dst:
                    continue
                key = (src, dst)
                if key in seen:
                    continue
                seen.add(key)
                edges.append(key)
    return edges


def causal_edges():
    # type: () -> List[Tuple[str, str]]
    """Все экспертные рёбра DAG: intra-module + cross-module + meta.

    Источник — ``npl_modules.merge_all_causal_links()``. Дубликаты
    ``(src, dst)`` схлопываются. Сейчас это ~795 уникальных рёбер.

    Returns
    -------
    list of (str, str)
        Пары (причина, следствие), порядок стабильный.
    """
    return _expand_links(merge_all_causal_links())


def feature_causal_edges():
    # type: () -> List[Tuple[str, str]]
    """Рёбра только между L1-признаками (без score_* / pred_* / цели).

    Нужны генератору синтетики: значения текут вдоль этого подграфа.

    Returns
    -------
    list of (str, str)
    """
    allowed = set(all_feature_names())
    out = []  # type: List[Tuple[str, str]]
    for src, dst in causal_edges():
        if src in allowed and dst in allowed:
            out.append((src, dst))
    return out


def graph_node_names():
    # type: () -> List[str]
    """Имена узлов полного stacking-графа в стабильном порядке.

    Порядок: уникальные L1 → ``score_*`` → meta-фичи (pred/zone) →
    ``score_meta`` → цель → всё, что ещё встретилось в ``causal_edges``.
    """
    from npl.catalogs import target_name

    names = []  # type: List[str]
    seen = set()  # type: Set[str]

    def _add(name):
        if name not in seen:
            seen.add(name)
            names.append(name)

    for col in all_feature_names():
        _add(col)
    for col in score_names():
        _add(col)
    for col in meta_feature_names():
        _add(col)
    _add("score_meta")
    _add(target_name())
    for src, dst in causal_edges():
        _add(src)
        _add(dst)
    return names


def parents_map(edges=None):
    # type: (Optional[List[Tuple[str, str]]]) -> Dict[str, List[str]]
    """Словарь ``ребёнок → список родителей`` (без дублей).

    Parameters
    ----------
    edges : list of (str, str) or None
        По умолчанию ``feature_causal_edges()``.

    Returns
    -------
    dict
        Для каждого L1-признака есть ключ, даже если родителей нет.
    """
    edges = edges if edges is not None else feature_causal_edges()
    p = defaultdict(list)  # type: Dict[str, List[str]]
    for src, dst in edges:
        if src not in p[dst]:
            p[dst].append(src)
    for col in all_feature_names():
        p.setdefault(col, [])
    return dict(p)


parents_map = parents_map


def is_dag(edges=None):
    # type: (Optional[List[Tuple[str, str]]]) -> bool
    """Топопроверка Кана: ``True``, если среди рёбер нет циклов.

    Parameters
    ----------
    edges : list of (str, str) or None
        По умолчанию полный экспертный DAG (``causal_edges()``).
    """
    edges = edges if edges is not None else causal_edges()
    nodes = set()  # type: Set[str]
    for src, dst in edges:
        nodes.add(src)
        nodes.add(dst)
    nodes.update(all_feature_names())
    indeg = dict((n, 0) for n in nodes)
    children = defaultdict(list)
    for src, dst in edges:
        children[src].append(dst)
        indeg[dst] += 1
    q = deque([n for n, g in indeg.items() if g == 0])
    seen = 0
    while q:
        n = q.popleft()
        seen += 1
        for child in children[n]:
            indeg[child] -= 1
            if indeg[child] == 0:
                q.append(child)
    return seen == len(nodes)


def reverse_time_violations(edges=None):
    # type: (Optional[List[Tuple[str, str]]]) -> List[Tuple[str, str]]
    """Рёбра «длинное окно → короткое» того же base-имени.

    Окна распознаём по суффиксам ``_12`` / ``_6`` / ``_3`` и ``_w12``…
    У корректного DAG список пустой: причина не может быть более поздним
    агрегатом, чем следствие.

    Parameters
    ----------
    edges : list of (str, str) or None
        По умолчанию только L1-рёбра.

    Returns
    -------
    list of (str, str)
        Нарушения; для боевого ``npl_modules`` ожидается ``[]``.
    """
    edges = edges if edges is not None else feature_causal_edges()
    bad = []  # type: List[Tuple[str, str]]
    order = {12: 2, 6: 1, 3: 0}

    def window_of(name):
        # type: (str) -> Optional[Tuple[str, int]]
        for w in (12, 6, 3):
            for token in ("_w{0}".format(w), "_{0}".format(w)):
                if name.endswith(token):
                    return name[: -len(token)], w
        return None

    for src, dst in edges:
        ws, wd = window_of(src), window_of(dst)
        if ws and wd and ws[0] == wd[0] and order[ws[1]] > order[wd[1]]:
            bad.append((src, dst))
    return bad


is_dag = is_dag
reverse_time_violations = reverse_time_violations
