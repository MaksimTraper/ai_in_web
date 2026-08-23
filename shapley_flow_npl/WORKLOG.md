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

- L1-признаки: **506** уникальных (`all_feature_names()`; сумма L1-модулей 510,
  `is_fzn_risk_segm` в пяти доменах). 522 в `npl_modules/NOTES.md` — это
  уникальные имена L1+meta.
- Meta: 16 (`*_pred_0-90` / `*_pred_90-180`, zone).
- Узлы стекинга: 506 + 16 + 6 `score_*` + `score_meta` + цель = **530**.
- Рёбра `merge_all_causal_links`: **795** уникальных пар (intra + cross).
- После `build_stacking_graph`: **1313** рёбер
  (`sum(len(n.args))` = 795 экспертных + 510 `feature→score_*` + входы меты + цель).
- Источники: **78**. DAG: да. `reverse_time_violations`: `[]`.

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

Smoke пишет CSV/JSON в `artifacts/smoke/`, полный прогон — в `artifacts/`
(каталог полного прогона smoke не затирает).

Параметры smoke: `N=400`, `NRUNS=1`, `N_FG=2`, `SEED=7`, KernelSHAP выключен.
Критерий — **Shapley Flow**, не сравнение с KernelSHAP/ASV.
Прогон: `GraphExplainer.shap_values` реально отработал (`bruteforce sampling` 1/1, 61.5 с).

| проверка | факт |
|----------|------|
| `is_dag` | **True** |
| `reverse_time_violations` | **[]** |
| L1 / expert edges | 506 / 795 |
| graph nodes / edges / sources | **530 / 1313 / 78** |
| stacking `auc_meta` (N=400) | 0.794 |
| `CreditFlow` | да; матрица SF shape `(2, 506)` |
| `sf_ranking_table` | непустой (см. head ниже) |
| conservation client0 | `pred_fg=0.7783`, `pred_bg=0.0624`, `delta=0.7159`, `credit_meta_to_target=0.7159`, `sum_score_to_meta=0.7159`, **`gap_delta=-2e-8`**, **`gap_meta=0.0`**, `max_feat_score_gap=1e-8` |
| recovery@15 mean (n_fg=2) | precision=**0.100**, recall=**0.100** (скромно; на полном N=3000 / n_fg=1000 SF recall был 0.363) |
| KernelSHAP | пропущен (`SKIP_KERNEL=1`) |

Рейтинг SF client0 (y=1, pred=0.534), head:

1. `penalties_D_rel_revenue_cur` (transactions, −0.327)
2. `dt_weighed_is_black_zone_max` (client_environment, −0.202)
3. `count_cart_2_db_rel_appg_sum_1` (transactions, −0.199)
4. `dt_cnt_fact_oper_mean` (client_environment, −0.189)
5. `is_fzn_risk_segm` (client_environment, +0.186) — драйвер, source

Hits@15 client0: `is_fzn_risk_segm` (precision/recall 0.133). Client1 (y=0): `paidmoney_rel_ssud_zad_rub` в top-15 (сток-драйвер), recall 0.067.

Честно: на двух smoke-клиентах recall драйверов низкий — модель на N=400 слабее (AUC 0.79 vs 0.90 на полном), nruns=1. Conservation и DAG выглядят здраво. На полном прогоне (уже в PR, `artifacts/summary.json`) SF recovery@15 = 0.363 при conservation ~1e-8.
