# NPL 5+ domain stacking + Shapley Flow

Интерпретируемый stacking для таргета **NPL 5+**. Кредиты считаются по рёбрам causal graph (Shapley Flow), а не плоским SHAP.

```
finance | claims | credit_history | transactions | client_environment | project_rp
    → score_* (XGB)
meta: score_* + zone → P(NPL 5+)
```

Полный граф: **522 признака + 7 score + 1 target = 530 узлов**.

## Запуск

Из корня `shapley_flow_npl`:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=. python -u scripts/run_full_sf.py
```

Переменные:

| env | default | смысл |
|-----|---------|--------|
| `N` | 3000 | размер синтетики |
| `SEED` | 7 | seed |
| `NRUNS` | 8 | Monte Carlo timelines Shapley Flow |
| `N_FG` | 8 | число foreground-клиентов |
| `SMOKE` | 0 | `1` — короткий прогон (nruns=1, n_fg=2, N=400) |

Ожидаемое время полного прогона: порядка **2–3 часов** на 530 узлах при `NRUNS=8`.

Артефакты пишутся в `artifacts/`.
