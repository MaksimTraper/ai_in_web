from __future__ import annotations

import pandas as pd
import streamlit as st


def metrics_dataframe(result: dict) -> pd.DataFrame:
    payload = result.get("result_payload") or {}
    rows = [
        {"metric": "prompt_tokens", "value": payload.get("prompt_tokens", 0)},
        {"metric": "output_tokens", "value": payload.get("output_tokens", 0)},
        {"metric": "duration_ms", "value": payload.get("duration_ms", result.get("duration_ms", 0))},
        {"metric": "creativity_x100", "value": round(float(payload.get("creativity", 0)) * 100, 2)},
    ]
    return pd.DataFrame(rows)


def render_metrics_chart(result: dict) -> None:
    df = metrics_dataframe(result)
    chart_df = df.set_index("metric")
    st.bar_chart(chart_df)