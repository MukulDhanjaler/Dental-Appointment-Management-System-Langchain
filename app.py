"""Streamlit web deployment for the Dental Appointment Management System."""

import os
from dotenv import load_dotenv
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

load_dotenv()

from dental_agent.agent import build_dental_graph
from dental_agent.config.settings import MODEL_NAME, TEMPERATURE, VALID_SPECIALIZATIONS
from dental_agent.tools.csv_reader import _load_df

st.set_page_config(
    page_title="Dental Appointment Management System",
    page_icon="🦷",
    layout="wide",
)


def _resolve_api_key() -> str:
    """Resolve XAI_API_KEY from environment, Streamlit secrets, or session state."""
    env_key = os.getenv("XAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("XAI_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return st.session_state.get("sidebar_xai_api_key", "").strip()


@st.cache_resource
def _get_graph(api_key: str, model_name: str, temperature: float):
    """Cache the compiled LangGraph instance per credential/model tuple."""
    return build_dental_graph(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
    )


def _extract_reply(messages: list) -> str:
    """Extract the final assistant text reply from LangGraph output messages."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            return str(msg.content)
    return "I completed the request, but no text response was returned."


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "lc_history" not in st.session_state:
        st.session_state.lc_history = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


_init_session_state()

# Sidebar configuration & live schedule summary
with st.sidebar:
    st.title("🦷 Dental Assistant")
    st.caption("Powered by LangGraph + Grok-4 (xAI)")

    configured_key = _resolve_api_key()
    if os.getenv("XAI_API_KEY", "").strip():
        st.success("`XAI_API_KEY` loaded from environment")
    else:
        st.text_input(
            "xAI API Key",
            type="password",
            key="sidebar_xai_api_key",
            placeholder="xai-...",
            help="Required to run Grok-4 requests. Get one at console.x.ai.",
        )

    selected_model = st.text_input("Model", value=MODEL_NAME)

    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.rerun()

    st.divider()
    st.subheader("Quick Examples")
    examples = [
        "Show available slots for an orthodontist",
        "What appointments does patient 1000048 have?",
        "Book patient 1000082 with Emily Johnson on 5/10/2026 9:00",
        "Cancel appointment for patient 1000082 at 5/10/2026 9:00",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_prompt = ex

    st.divider()
    try:
        schedule_df = _load_df()
        total_slots = len(schedule_df)
        open_slots = int(schedule_df["is_available"].sum())
        booked_slots = total_slots - open_slots
        st.subheader("Schedule Snapshot")
        col1, col2 = st.columns(2)
        col1.metric("Open Slots", f"{open_slots:,}")
        col2.metric("Booked", f"{booked_slots:,}")
    except Exception as exc:
        st.warning(f"Could not load schedule CSV: {exc}")

# Main layout tabs
tab_chat, tab_schedule = st.tabs(["💬 Appointment Chat", "📅 Live Schedule Explorer"])

with tab_chat:
    st.header("Dental Appointment Management System")
    st.write(
        "Ask about open slots, look up patient appointments, or book, cancel, "
        "and reschedule visits in natural language."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask about appointments, doctors, or booking...")
    if st.session_state.pending_prompt and not user_prompt:
        user_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        api_key = _resolve_api_key()
        if not api_key:
            err_msg = (
                "Please enter your `XAI_API_KEY` in the sidebar (or set it in `.env` / "
                "deployment secrets) to run the assistant."
            )
            with st.chat_message("assistant"):
                st.warning(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
        else:
            st.session_state.lc_history.append(HumanMessage(content=user_prompt))
            with st.chat_message("assistant"):
                with st.spinner("Checking schedule and processing request..."):
                    try:
                        graph = _get_graph(api_key, selected_model, TEMPERATURE)
                        result = graph.invoke(
                            {"messages": st.session_state.lc_history},
                            config={"recursion_limit": 20},
                        )
                        final_messages = result.get("messages", [])
                        reply = _extract_reply(final_messages)
                        if final_messages:
                            st.session_state.lc_history = final_messages
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    except Exception as exc:
                        st.session_state.lc_history.pop()
                        err_text = f"Error calling xAI / LangGraph: {exc}"
                        st.error(err_text)
                        st.session_state.messages.append({"role": "assistant", "content": err_text})

with tab_schedule:
    st.subheader("Live Doctor Availability (`doctor_availability.csv`)")
    try:
        df_view = _load_df()
        f_col1, f_col2, f_col3 = st.columns(3)
        spec_filter = f_col1.selectbox(
            "Specialization",
            ["All"] + VALID_SPECIALIZATIONS,
        )
        status_filter = f_col2.selectbox(
            "Status",
            ["Available Only", "Booked Only", "All"],
        )
        patient_search = f_col3.text_input("Patient ID (optional)", placeholder="e.g. 1000048")

        filtered = df_view.copy()
        if spec_filter != "All":
            filtered = filtered[filtered["specialization"] == spec_filter]
        if status_filter == "Available Only":
            filtered = filtered[filtered["is_available"]]
        elif status_filter == "Booked Only":
            filtered = filtered[~filtered["is_available"]]
        if patient_search.strip():
            filtered = filtered[filtered["patient_to_attend"] == patient_search.strip()]

        st.caption(f"Showing {min(len(filtered), 200)} of {len(filtered):,} matching rows")
        st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Failed to load schedule data: {exc}")
