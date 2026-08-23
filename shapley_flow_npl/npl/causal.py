"""Экспертный DAG из ``npl_modules``: intra-module + cross-module + meta."""

from typing import Any, Dict, List, Optional, Set, Tuple  # noqa: F401
from collections import defaultdict, deque

from npl.catalogs import all_feature_names, meta_feature_names, score_names
from npl_modules import merge_all_causal_links


def _as_list(names):
    # type: (Any) -> List[str]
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
    """Все экспертные рёбра ``npl_modules.merge_all_causal_links``."""
    return _expand_links(merge_all_causal_links())


def feature_causal_edges():
    # type: () -> List[Tuple[str, str]]
    """Только рёбра между L1-признаками (для синтетики)."""
    allowed = set(all_feature_names())
    out = []  # type: List[Tuple[str, str]]
    for src, dst in causal_edges():
        if src in allowed and dst in allowed:
            out.append((src, dst))
    return out


def graph_node_names():
    # type: () -> List[str]
    """Узлы полного stacking-графа: L1 + score_* + meta + цель."""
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
    """Словарь ``ребёнок -> список родителей``."""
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
    """Топопроверка: нет циклов."""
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
    """Рёбра с длинного окна на короткое того же base (должно быть [])."""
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
