# Итог: NPL 5+ stacking + Shapley Flow

Локальная фиксация работы (не только чат). Дата: 2026-08-23.

## Что сделано

1. **Экспертный DAG** из `Shapley-Flow/examples/npl_modules` восстановлен в
   `shapley_flow_npl/npl_modules/` (включая `client_environment`).
   Имена признаков совпадают с пользовательским каталогом. Выдуманных
   `pad_feat_*` / `txn_stock` / `*_aux` нет.
2. **Код функций вынесен из ноутбука** в пакет `npl/`. В
   `notebooks/npl_sf_e2e_flat_ranking_inline.ipynb` остался только пайплайн:
   импорт → данные → стекинг → граф → рейтинг → сравнение методов.
3. **Комментарии и docstring’и на русском** у публичных функций/классов
   (`npl/*.py`, `npl_modules/*.py`, `stacking_flow_utils.py`, вендор `flow.py`).
   Type hints в стиле Python 3.6: `List`/`Dict`/`Optional` и комментарии `# type:`.
4. Справочник классов вендора: `npl/inspect_utils.py` (`dump_class` / `dump_flow_api`).

## Где какой код

| Файл | Роль |
|------|------|
| `npl_modules/*.py` | каталоги фичей и экспертные рёбра DAG |
| `npl/catalogs.py` | имена колонок, драйверы, `score_*` |
| `npl/causal.py` | развернуть `merge_all_causal_links` в рёбра, проверка DAG |
| `npl/synthetic.py` | синтетика вдоль DAG |
| `npl/stacking.py` | OOF XGB доменов + мета |
| `npl/flow_utils.py` | Graph, `|credit(f→score)|`, ASV, conservation |
| `npl/audit.py` | recovery / TreeSHAP / KernelSHAP |
| `npl/inspect_utils.py` | печать docstring’ов вендора |
| `scripts/run_full_sf.py` | полный прогон без ноутбука |
| `npl_modules/NOTES.md` | счётчики фичей/рёбер и как собирался DAG |

## Цифры графа

- L1-признаки: **506** уникальных (сумма модулей 526, `is_fzn_risk_segm` общий).
- Meta: 16 (`*_pred_0-90` / `*_pred_90-180`, zone).
- Узлы стекинга: +6 `score_*` + `score_meta` + цель ≈ **530**.
- Рёбра `merge_all_causal_links`: **795** уникальных пар (intra + cross).
- DAG: да. Рёбра «длинное окно → короткое»: нет.

## Как гонять

```bash
cd shapley_flow_npl
pip install -r requirements.txt
PYTHONPATH=. python -u scripts/run_full_sf.py          # полный
SMOKE=1 PYTHONPATH=. python -u scripts/run_full_sf.py  # короткий
```

Ноутбук: `notebooks/npl_sf_e2e_flat_ranking_inline.ipynb` (ячейки только пайплайн).
Walkthrough: `notebooks/npl_pipeline_walkthrough.ipynb`.

## Как читать рейтинг

Основной отчёт — `|credit(feature → score_domain)|`. Это уже ΔP(NPL).
Не умножать на `credit(score → target)`. ASV — только источники (стоки = 0).
SF постмодельный: переобучили стекинг → пересобрали Graph → заново `shap_values`.
