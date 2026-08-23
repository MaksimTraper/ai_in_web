# Итог: NPL 5+ stacking + Shapley Flow

Локальная фиксация работы (не только чат). Дата: 2026-08-23.

## Что сделано

1. **Экспертный DAG** из `npl_modules/` (включая `client_environment`).
   Имена признаков совпадают с пользовательским каталогом. Выдуманных
   `pad_feat_*` / `txn_stock` / `*_aux` нет.
2. **Код функций вынесен из ноутбука** в пакет `npl/`. В обоих ноутбуках
   только пайплайн: импорт → данные → стекинг → граф → рейтинг.
   В code cells **нет** `def` / `class`.
3. **Комментарии и docstring’и на русском** у публичных функций
   (Args/Returns). Type hints в стиле Python 3.6: `List`/`Dict`/`Optional`
   из `typing`, без `list[str]`, без `X | Y`, без
   `from __future__ import annotations`, без `@dataclass`.
   В `transactions.py` убран walrus `:=` (это 3.8+).
4. Справочник вендора: `npl/inspect_utils.py` (`dump_class` / `dump_flow_api`).
5. Карта имён: `FUNCTION_MAP.md`.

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

## Цифры графа (каталог)

- L1-признаки: **522** уникальных (сумма модулей 526, `is_fzn_risk_segm` в пяти доменах).
- Meta: 16 (`*_pred_0-90` / `*_pred_90-180`, zone).
- Узлы стекинга: +6 `score_*` + `score_meta` + цель ≈ **530**.
- Рёбра `merge_all_causal_links`: **795** уникальных пар (intra + cross).
- После `build_stacking_graph` рёбер больше (~953): плюс `feature → score_*`,
  `score_* → score_meta`, `score_meta → NPL_5+`.
- DAG: да. Рёбра «длинное окно → короткое»: нет.

## Как гонять Shapley Flow

```bash
cd shapley_flow_npl
pip install -r requirements.txt
PYTHONPATH=. python -u scripts/run_full_sf.py                 # полный
SMOKE=1 SKIP_KERNEL=1 PYTHONPATH=. python -u scripts/run_full_sf.py
```

Ноутбук: `notebooks/npl_sf_e2e_flat_ranking_inline.ipynb` (ячейки только пайплайн).
Walkthrough: `notebooks/npl_pipeline_walkthrough.ipynb`.

Основной отчёт — `|credit(feature → score_domain)|`. Это уже ΔP(NPL).
Не умножать на `credit(score → target)`. ASV — только источники (стоки = 0).
SF постмодельный: переобучили стекинг → пересобрали Graph → заново `shap_values`.

## Проверка Shapley Flow (smoke)

Команда:

```bash
cd shapley_flow_npl
SMOKE=1 SKIP_KERNEL=1 PYTHONPATH=. python -u scripts/run_full_sf.py
```

Параметры smoke: `N=400`, `NRUNS=1`, `N_FG=2`, `SEED=7`, KernelSHAP выключен.
Критерий — **Shapley Flow**, не сравнение с KernelSHAP/ASV.

Результаты (заполняются после прогона, см. секцию ниже после smoke):

| проверка | ожидание | факт |
|----------|----------|------|
| `is_dag` | True | *pending smoke* |
| `reverse_time_violations` | `[]` | *pending smoke* |
| graph nodes / edges / sources | ~530 / ~953 / корни DAG | *pending smoke* |
| `CreditFlow` / `sf_ranking_table` | непустой рейтинг | *pending smoke* |
| conservation `gap_delta`, `gap_meta` | не огромные (~1e-8 на полном прогоне) | *pending smoke* |
| recovery@15 vs `DRIVERS` | честно задокументировать; на smoke может быть скромный recall | *pending smoke* |
