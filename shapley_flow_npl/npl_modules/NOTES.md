# NPL modules extraction notes

Source: cloud-agent transcript `bc-8038eabf-162c-443a-b1e3-61623d15d64b`
(`examples/npl_modules/*.py` created from user-pasted catalogs, then patched in-place).

Extraction: replayed all 39 applied `search_replace` diffs (create + later DAG refinements).
Python files are the **last complete version** after graph edits (msgs ~1507–1705), not the first draft.
Catalog feature names in those files match the user paste **exactly** (0 name mismatches).
No invented names (`pad_feat`, `txn_stock`, `*_aux`) appear.

Status: **complete** for all 8 Python modules, catalogs, and expanded `add_causes_effects` edges.

---

## Feature counts per module

Counts exclude metadata `inn` / `date` / `target`. User-paste names == `*_MODEL_FEATURES`.

| Module | Groups (user JSON) | Features in model | Score name |
|--------|--------------------|-------------------|------------|
| finance | 5 (`null`, Другое, Финансовые показатели, Выручка, Риск сегменты) | 117 | `score_finance` |
| claims | 5 | 40 | `score_claims` |
| credit_history | 14 | 98 | `score_credit_history` |
| transactions | 26 | 182 | `score_transactions` |
| client_environment | 4 | 61 | `score_client_environment` |
| project_rp | 3 | 12 | `score_project_rp` |
| meta | 3 | 16 | `score_meta` |
| **sum of per-module sizes** | | **526** | |
| **unique names** | | **522** (`is_fzn_risk_segm` counted in 5 L1 modules) | |

`inn`/`date` are in every L1 catalog; meta also has `target` (not in the model).

---

## Shared features

**In more than one module catalog / `*_MODEL_FEATURES`:**

- `is_fzn_risk_segm` — finance, claims, credit_history, transactions, client_environment
  (not in project_rp or meta catalogs; still used as a **cross-module cause** into project_rp escrow features)

Declared explicitly:

- `CLAIMS_SHARED_WITH_FINANCE = {"is_fzn_risk_segm"}`
- `CREDIT_HISTORY_SHARED_FEATURES = {"is_fzn_risk_segm"}`

**Cross-module anchors** (feature lives in one module, appears as src/dst in another module’s `build_*_cross_module_links`):

- finance → claims: `other_fund_to_asset_qty_curr_year`, `debt_due_to_debt_qty_curr_year`, `debt_on_assets` → `base1_otv` / `base2_ist` / `c_claim_sum_rel_mean_12`
- finance → credit_history: `plan_oper_sum_6_rel_asset`, `cur_asset_diff_prev_q_3`, `exposure_rel_asset`, `debt_on_assets`, `proceeds_by_q_ltm_rel_prev_q_4`
- finance → transactions: `cash_curr_year`, `var01_cash_to_asset1`, ЕКС ratios (`penalties_D_sum_3_rel_cash`, `salary_D_sum_3_rel_debt`, …), `clear_turnover_sum_3_rel_debt`, `profit_b_tax`
- credit_history → claims: `cnt_fact_oper`, `days_of_delay_sum_sum_6` → `base1_otv`, `dynamic_otv`
- credit_history → transactions: same delay pair → `other_banks_delays_D_max_3`, `count_cart_db_rel_prev_1`; `base3_plan_oper_6` → plan_dev coverage
- credit_history → client_environment: `cnt_fact_oper`, `days_of_delay_sum_sum_6`, `kr_rating_25_max_12`, `kr_rating_26_max_12`, `restr_max_12`, `credit_history_quality`
- transactions → client_environment: `counterparties_quantity`, `dynamic_oborot_act`
- credit_history / finance → project_rp: `ssud_zad_rub_rel_exposure`, `ssud_zad_rub_rel_mean_6`, `plan_oper_sum_6_*`, `base3_plan_oper_6`, `proceeds_by_q_ltm_rel_prev_q_4`, `dynamic_oborot_act`, `tip_kr_4_max_12`, `is_fzn_risk_segm`
- credit_history → meta: `is_green_zone_sbl`, `sbl_zone`, `stage_code_1`, `cnt_fact_oper` → zone / preds

---

## How the DAG was built

Target: **NPL 5+**. One causal graph per L1 domain, plus cross-module edges, plus meta.

**Clusters** (semantic, for docs / `group_nodes`; edges are not limited to cluster interiors):

- finance: капитал, внеоборотные/оборотные активы, P&L, долг, оборачиваемость, выручка, операционные потоки ЕКС/1С, плановые погашения, риск-сегмент
- claims: ответчик vs истец, банкротство (`pravo_judge_*_1` / `*_1_5`), взыскания (`c_claim_to_pay_*`)
- credit_history: exposure/ссуда, договоры/выдачи, debt service, `tip_kr_*`, гарантии/лимиты, просрочка, IFRS stage/quality, резервы, реструктуризация/рейтинг, СберЛизинг/зона, ФЖН
- transactions: картотека К1/К2, кассовый разрыв, CTM просрочки/взыскания, ФНС `share_claim_*`, оборот/выручка, входящие `_K_` vs исходящие `_D_` потоки
- client_environment: credit vs debit networks, risk zones, restruct, partner signals
- project_rp: остатки эскроу, покрытие plan_oper, макро (`ind_83`, `ind_66`)
- meta: horizon 0–90 vs 90–180 per domain + client zone

**Temporal windows** (repeated pattern: fresh observation → rolling stats → YoY):

- Typical suffixes: `_rel_prev_1` → `_rel_mean_{3,6,12}` / `_rel_median_{3,6,12}` → `_rel_prev_12` / `_rel_appg_*`
- Balance sheet: `*_year_before_last` → `*_last_year` / `*_beginning` → `*_curr_year`
- credit_history types: `tip_kr_*_max_3` → `max_6` → `max_12`; same for `kr_rating_25/26`, `restr_max_*`
- transactions ЕКС flows: `_FLOW_ANCHORS` (usually `rel_prev_1`; `perechisl_fl_D` anchors at `rel_mean_6` because `rel_prev_1` is absent) → `_FLOW_WINDOWS`
- Kartoteka: K1 постановки (`count_cart_db_*`) → K2 (`count_cart_2_db_*`) escalation; db → cr movements
- meta: `{domain}_pred_0-90` → `{domain}_pred_90-180`

**Causal principles (from module docstrings):**

1. Raw / stock / “prev_1” nodes cause aggregates and ratios (so Shapley Flow does not smear importance across correlated windows).
2. Domain chains: P&L (cost → sale_profit → PBT → EBIT); claims (court flags → claim sums → awarded `c_claim_to_pay`); credit (originations → ssud/exposure → delay → stage/quality → reserves); transactions (kartoteka + mandatory payments ст. 855 → cash-gap); client_env (unweighted network → weighted / zone / contagion cr↔dt); escrow (paidmoney prev → means → coverage vs plan).
3. `is_fzn_risk_segm` is a root that fans into domain-specific stress (exposure, project finance `tip_kr_4`, escrow, судебная активность, rent / plan_dev).
4. Remaining unspecified linear relations were intended to be filled by `graph.fit_missing_links(X, method='linear')` (stated in finance docstring). Explicit edges above are the authored DAG.

---

## Stacking score names

L1 `BaseModelSpec.score_name` → meta horizon features via `SCORE_TO_PRED_PREFIX`:

| score | pred prefix | meta columns |
|-------|-------------|--------------|
| `score_finance` | `finance_pred` | `finance_pred_0-90`, `finance_pred_90-180` |
| `score_claims` | `claims_pred` | `claims_pred_0-90`, `claims_pred_90-180` |
| `score_credit_history` | `credit_history_pred` | `credit_history_pred_0-90`, `credit_history_pred_90-180` |
| `score_transactions` | `transactions_pred` | `transactions_pred_0-90`, `transactions_pred_90-180` |
| `score_client_environment` | `client_environment_pred` | `client_environment_pred_0-90`, `client_environment_pred_90-180` |
| `score_project_rp` | `project_rp_pred` | `project_rp_pred_0-90`, `project_rp_pred_90-180` |
| `score_meta` | (second-level model on the 16 meta features) | — |

`build_meta_cross_module_links` adds `score_*` → both horizon preds, plus zone wiring from credit_history.

Architecture (from the notebook created in the same transcript):

```
module features → score_<domain> ─┐
                                 ├─→ meta (XGB, score_meta) → NPL_5+
score_* → {domain}_pred_{0-90,90-180} ─┘
```

`merge_all_causal_links()` concatenates all intra-module builders plus all `build_*_cross_module_links`.

---

## Edges file

`edges.json` / `edges.txt`: every expanded `(src, dst)` from `CausalLinks.add_causes_effects`, including loops (`tip_kr_*`, flow anchors) after executing the builders with a stub `CausalLinks`.

| module | intra | cross | total |
|--------|------:|------:|------:|
| finance | 178 | 0 | 178 |
| claims | 75 | 6 | 81 |
| credit_history | 127 | 14 | 141 |
| transactions | 205 | 29 | 234 |
| client_environment | 61 | 16 | 77 |
| project_rp | 17 | 20 | 37 |
| meta | 27 | 20 | 47 |
| **all** | **690** | **105** | **795** |

All 795 pairs are unique.

---

## Files written

- `finance.py`, `claims.py`, `credit_history.py`, `transactions.py`, `client_environment.py`, `project_rp.py`, `meta.py`, `__init__.py` — last production sources from the transcript
- `catalogs.json` — user-pasted nested JSON (`{module: {group: {feat: {description: ...}}}}`)
- `edges.json`, `edges.txt`
- `NOTES.md` (this file)
