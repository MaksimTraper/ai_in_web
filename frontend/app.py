from __future__ import annotations

import streamlit as st

from services.api_client import APIClient, APIClientError, BackendUnavailable
from ui.charts import render_metrics_chart

st.set_page_config(page_title="ML Service", page_icon="🤖", layout="wide")

client = APIClient()

st.title("ML Service Dashboard")
st.caption("FastAPI + Celery + Redis + Postgres + Streamlit + Nginx")

left, right = st.columns([1, 1])

with left:
    st.subheader("Health")
    try:
        health = client.health()
        st.success(f"Service status: {health['status']}")
        for name, component in health["components"].items():
            if component["healthy"]:
                st.write(f"✅ {name}: {component['message']}")
            else:
                st.write(f"❌ {name}: {component['message']}")
    except BackendUnavailable as exc:
        st.error("Сервис временно недоступен.")
        st.caption(str(exc))
    except APIClientError as exc:
        st.warning(str(exc))

with right:
    st.subheader("Generate")
    with st.form("generation_form"):
        prompt = st.text_area(
            "Prompt",
            value="Explain why reproducible containerized ML systems are reliable.",
            height=160,
        )
        creativity = st.slider("Creativity", 0.0, 1.0, 0.5, 0.05)
        max_new_tokens = st.slider("Max new tokens", 16, 512, 128, 16)
        use_websocket = st.checkbox("Статус через WebSocket (fallback — REST polling)", value=True)
        submitted = st.form_submit_button("Run generation")

    if submitted:
        if not prompt.strip():
            st.error("Введите непустой запрос.")
        else:
            try:
                with st.spinner("Task is running..."):
                    task = client.create_generation_task(prompt, creativity, max_new_tokens)
                    task_id = task["task_id"]
                    placeholder = st.empty()

                    def on_status_update(status_payload: dict) -> None:
                        placeholder.info(
                            f"Task {task_id}: {status_payload.get('status')} "
                            f"(via {'WebSocket' if use_websocket else 'REST'})"
                        )

                    final_status = client.wait_for_task(
                        task_id,
                        on_status_update,
                        prefer_websocket=use_websocket,
                    )

                    if final_status not in {"succeeded", "failed"}:
                        st.warning("Задача ещё не завершилась в пределах ожидания.")
                    else:
                        result = client.get_task_result(task_id)
                        if result["status"] == "succeeded":
                            st.success("Готово")
                            st.text_area("Result", value=result.get("result_text") or "", height=220)
                            render_metrics_chart(result)
                        else:
                            st.error(result.get("error_message") or "Task failed")
            except BackendUnavailable:
                st.error("Сервис временно недоступен.")
            except APIClientError as exc:
                st.error(str(exc))

st.divider()
st.subheader("Recent tasks")
try:
    recent = client.list_tasks(limit=10)
    if recent.get("items"):
        st.dataframe(recent["items"], use_container_width=True)
    else:
        st.caption("Задач пока нет.")
except BackendUnavailable:
    st.error("Сервис временно недоступен.")
except APIClientError as exc:
    st.warning(str(exc))

st.divider()
st.subheader("How it works")
st.write("UI talks only to the REST API through the reverse proxy, while long tasks are processed by Celery workers.")