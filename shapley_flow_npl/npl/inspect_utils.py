# -*- coding: utf-8 -*-
"""Справка по публичному API вендора Shapley Flow.

Печать docstring'ов классов и функций из ``vendor/flow.py``.
Сами определения живут в вендоре; здесь только удобный дамп для ноутбука.
"""

from typing import Any, List, Optional  # noqa: F401
import inspect
import sys
from pathlib import Path


def _ensure_vendor_on_path():
    # type: () -> None
    """Добавить ``vendor/`` в ``sys.path``, если его ещё нет."""
    root = Path(__file__).resolve().parents[1]
    vendor = str(root / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


def dump_class(cls, title=None):
    # type: (type, Optional[str]) -> None
    """Напечатать русский docstring класса и его публичных методов.

    Parameters
    ----------
    cls : type
        Класс (``Graph``, ``Node``, ``BaseModelSpec``, ...).
    title : str or None
        Необязательный заголовок перед именем класса.
    """
    print("=" * 72)
    if title:
        print(title)
    print("class", cls.__name__)
    print(inspect.getdoc(cls) or "(нет docstring)")
    for name, meth in inspect.getmembers(cls, predicate=inspect.isfunction):
        if name.startswith("_") and name not in (
            "__init__", "__next__", "__repr__", "__iter__", "__len__",
        ):
            continue
        print("-" * 40)
        print("def {}{}".format(name, inspect.signature(meth)))
        print(inspect.getdoc(meth) or "(нет docstring)")


def dump_flow_api():
    # type: () -> None
    """Справочник боевых классов Shapley Flow (кредит на рёбрах).

    Импортирует ``vendor/flow.py`` и печатает docstring каждого класса
    и вспомогательных функций ``create_linear_f`` / ``create_xgboost_f`` /
    ``get_source_nodes`` / ``topo_sort``.
    """
    _ensure_vendor_on_path()
    from flow import (  # type: ignore
        CausalLinks,
        CreditFlow,
        Graph,
        GraphExplainer,
        GraphIterator,
        Node,
        ParallelCreditFlow,
        create_linear_f,
        create_xgboost_f,
        get_source_nodes,
        topo_sort,
    )

    classes = [
        GraphIterator, CausalLinks, Graph, Node,
        CreditFlow, GraphExplainer, ParallelCreditFlow,
    ]  # type: List[type]
    for cls in classes:
        dump_class(cls)
    print("=" * 72)
    for fn in (create_linear_f, create_xgboost_f, get_source_nodes, topo_sort):
        print("---", fn.__name__)
        print(inspect.getdoc(fn))


# Алиасы под имена, которые раньше жили в ноутбуке.
dump_class = dump_class
dump_flow_api = dump_flow_api
