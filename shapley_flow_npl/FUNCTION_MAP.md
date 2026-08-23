# Карта функций NPL stacking + Shapley Flow

Имена ниже — **фактические** из `.py` на диске. Ноутбуки их только вызывают.

## Ноутбук vs пакет

| Где | Что |
|-----|-----|
| `notebooks/npl_sf_e2e_flat_ranking_inline.ipynb` | markdown + импорты + последовательные вызовы. **Нет `def` / `class` в code cells.** |
| `notebooks/npl_pipeline_walkthrough.ipynb` | короткий walkthrough того же пайплайна |
| `npl/*.py`, `npl_modules/*.py`, `vendor/flow.py` | определения |
| `scripts/run_full_sf.py` | тот же пайплайн без Jupyter |

Константы ноутбука: `SMOKE`, `N`, `NRUNS`, `N_FG`, `SEED`, `SKIP_KERNEL`.

Атрибуты стекинга: `stacking.X_enriched`, `stacking.auc_meta`, `stacking.specs`.

Алиасы со старого ноутбука (не новые API):

- `npl.flow_utils.flat_ranking_inline` → `sf_ranking_table`
- `npl.audit.show_rec` → `print_recovery`

## DAG из `npl_modules`

Экспертный граф, не эвристика окон / `pad_feat_*`.

| модуль | `*_MODEL_FEATURES` | intra / cross builders |
|--------|-------------------:|------------------------|
| `finance` | 117 | `build_finance_causal_links` (cross нет) |
| `claims` | 40 | `build_claims_causal_links`, `build_claims_cross_module_links` |
| `credit_history` | 98 | `build_credit_history_causal_links`, `build_credit_history_cross_module_links` |
| `transactions` | 182 | `build_transactions_causal_links`, `build_transactions_cross_module_links` |
| `client_environment` | 61 | `build_client_environment_causal_links`, `build_client_environment_cross_module_links` |
| `project_rp` | 12 | `build_project_rp_causal_links`, `build_project_rp_cross_module_links` |
| `meta` | 16 | `build_meta_causal_links`, `build_meta_cross_module_links` |

Сборка: `npl_modules.merge_all_causal_links()` → `npl.causal.causal_edges()`.

Счётчики (проверено `all_feature_names` / `build_stacking_graph`):
L1 **506** уникальных, meta 16, узлов стекинга **530**, экспертных рёбер **795**,
рёбер графа **1313**, источников **78**. DAG, `reverse_time_violations=[]`.

Shared-узел: `is_fzn_risk_segm`. Meta не входит в L1: горизонты `*_pred_0-90` / `*_pred_90-180` и `zone`.

`npl_modules` импортирует `CausalLinks` из локального `_causal_links.py`, чтобы каталог грузился без xgboost.

## `npl/`

| файл | публичные имена |
|------|-----------------|
| `catalogs.py` | `module_features`, `all_unique`, `all_feature_names`, `meta_feature_names`, `score_name`, `score_names`, `target_name`, `driver_module`, `DRIVERS`, `SOURCE_DRIVERS`, `SINK_DRIVERS`, `DOMAIN_ORDER`, `SHARED_RISK` |
| `causal.py` | `causal_edges`, `feature_causal_edges`, `graph_node_names`, `parents_map`, `is_dag`, `reverse_time_violations` |
| `synthetic.py` | `generate_dataset` |
| `stacking.py` | `BaseModelSpec`, `StackingResult`, `fit_stacking`, `create_booster_f` |
| `flow_utils.py` | `count_sources`, `frankenstein_split`, `enrich_with_scores`, `build_stacking_graph`, `explain_stacking`, `edge_credit_table`, `sf_ranking_table`, `asv_ranking_table`, `sf_credit_matrix`, `asv_credit_matrix`, `domain_credit_matrix`, `path_edges_table`, `summarize_stacking_credits`, `conservation_errors` |
| `audit.py` | `recovery_at_k`, `recovery_multi`, `stability_leaders`, `recovery_from_matrix`, `ranking_from_row`, `summarize_recovery`, `driver_rank_stats`, `topk_share`, `overlap_from_matrices`, `treeshap_matrix`, `treeshap_domain_contribs`, `recovery_sources_sinks`, `rank_overlap`, `stacking_predict_fn`, `kernelshap_matrix`, `kernelshap_rankings`, `print_recovery`, `domain_auc_table` |
| `inspect_utils.py` | `dump_class`, `dump_flow_api` |

## `npl_modules/` builders

На домен: `build_<domain>_causal_links`, `build_<domain>_cross_module_links` (кроме finance), `build_<domain>_spec`, `<domain>_catalog_dataframe`.

`stacking_flow_utils.BaseModelSpec` — **спека фабрики** для каталога (`score_name`, `factory`).  
`npl.stacking.BaseModelSpec` — **обученная** модель (`booster`, `oof_pred`, `auc`). Это разные классы.

## Вендор `vendor/flow.py`

`CausalLinks`, `add_causes_effects`, `Graph`, `Node`, `CreditFlow`, `GraphExplainer`, `ParallelCreditFlow`, `create_linear_f`, `create_xgboost_f`, `get_source_nodes`, `topo_sort`.

Кредит: `cf.edge_credit[src][dst]`. ASV: `cf.get_asv_edge_credit`.

## Пайплайн Shapley Flow

```text
generate_dataset
    → fit_stacking
    → enrich_with_scores
    → build_stacking_graph
    → frankenstein_split          # фон = 1 медианная строка
    → explain_stacking            # GraphExplainer.shap_values
    → sf_ranking_table            # |credit(f → score_d)|
    → conservation_errors
    → recovery_at_k
```

Основной отчёт — SF. ASV / KernelSHAP / TreeSHAP×meta — рядом, не вместо.
