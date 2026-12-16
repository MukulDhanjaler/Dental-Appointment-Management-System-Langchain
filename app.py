"""Streamlit web deployment for the Dental Appointment Management System."""

import os
import re
import pandas as pd
from dotenv import load_dotenv
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

load_dotenv()

from dental_agent.agent import build_dental_graph
from dental_agent.utils import sanitize_messages
from dental_agent.config.settings import (
    PROVIDER_CONFIGS,
    TEMPERATURE,
    VALID_DOCTORS,
    VALID_SPECIALIZATIONS,
    get_api_key_for_provider,
)
from dental_agent.tools.csv_reader import (
    _load_df,
    check_slot_availability,
    get_available_slots,
    get_patient_appointments,
    list_doctors_by_specialization,
)
from dental_agent.tools.csv_writer import (
    book_appointment,
    cancel_appointment,
    reschedule_appointment,
)

st.set_page_config(
    page_title="Dental Appointment Management System",
    page_icon="🦷",
    layout="wide",
)

PROVIDER_OPTIONS = {
    "demo": "Demo Mode (No API Key Required)",
    "groq": PROVIDER_CONFIGS["groq"]["label"],
    "gemini": PROVIDER_CONFIGS["gemini"]["label"],
    "openrouter": PROVIDER_CONFIGS["openrouter"]["label"],
    "openai": PROVIDER_CONFIGS["openai"]["label"],
    "xai": PROVIDER_CONFIGS["xai"]["label"],
}


def _resolve_api_key(provider: str) -> str:
    """Resolve API key from environment, Streamlit secrets, or sidebar input."""
    if provider == "demo":
        return "demo"
    env_key = get_api_key_for_provider(provider).strip()
    if env_key:
        return env_key
    cfg = PROVIDER_CONFIGS.get(provider, {})
    env_var = cfg.get("env_var", "")
    try:
        if env_var and str(st.secrets.get(env_var, "")).strip():
            return str(st.secrets.get(env_var)).strip()
        if provider == "gemini" and str(st.secrets.get("GOOGLE_API_KEY", "")).strip():
            return str(st.secrets.get("GOOGLE_API_KEY")).strip()
    except Exception:
        pass
    return st.session_state.get(f"sidebar_key_{provider}", "").strip()


def _detect_default_provider() -> str:
    """Pick a configured provider from env/secrets, otherwise default to Demo Mode."""
    env_pref = os.getenv("LLM_PROVIDER", "").lower().strip()
    if env_pref in PROVIDER_OPTIONS and _resolve_api_key(env_pref):
        return env_pref
    for prov in ("groq", "gemini", "openrouter", "openai", "xai"):
        if _resolve_api_key(prov):
            return prov
    return "demo"


@st.cache_resource
def _get_graph(provider: str, api_key: str, model_name: str, temperature: float, version: str = "v3"):
    """Cache the compiled LangGraph instance per provider/credential/model tuple."""
    return build_dental_graph(
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
    )


def _extract_reply(messages: list) -> str:
    """Extract the final assistant text reply from LangGraph output messages."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            if isinstance(msg.content, list):
                parts = [
                    str(block.get("text", ""))
                    for block in msg.content
                    if isinstance(block, dict) and block.get("text")
                ]
                joined = "\n".join(parts).strip()
                if joined:
                    return joined
            else:
                return str(msg.content)
    return "I completed the request, but no text response was returned."


def _match_doctor(lower_text: str) -> str:
    """Match full doctor name, or unique first/last name (e.g. 'Emily' -> 'emily johnson')."""
    for doc in VALID_DOCTORS:
        if doc in lower_text:
            return doc
    tokens = set(re.findall(r"[a-z]+", lower_text))
    matches = []
    for doc in VALID_DOCTORS:
        parts = doc.split()
        if any(part in tokens for part in parts):
            matches.append(doc)
    return matches[0] if len(matches) == 1 else ""


def _extract_slots(text: str) -> list[str]:
    """Extract date+time slots and normalize them to M/D/YYYY H:MM."""
    patterns = [
        r"\b\d{1,2}/\d{1,2}/\d{4}(?:\s+(?:at\s+)?)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b",
        r"\b\d{4}-\d{1,2}-\d{1,2}(?:\s+(?:at\s+)?)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b",
    ]
    raw_matches: list[tuple[int, str]] = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            raw_matches.append((m.start(), m.group(0)))
    raw_matches.sort(key=lambda item: item[0])

    normalized: list[str] = []
    for _, raw in raw_matches:
        cleaned = re.sub(r"\bat\b", " ", raw, flags=re.IGNORECASE).strip()
        # Require either a colon or am/pm so plain dates aren't misread as date+time
        if ":" not in cleaned and not re.search(r"(am|pm)$", cleaned, flags=re.IGNORECASE):
            continue
        try:
            dt = pd.to_datetime(cleaned, format="mixed", dayfirst=False)
            fmt = f"{dt.month}/{dt.day}/{dt.year} {dt.hour}:{dt.minute:02d}"
            if fmt not in normalized:
                normalized.append(fmt)
        except Exception:
            continue
    return normalized


def _format_slot_list(rows: list[dict], header: str) -> str:
    if not rows:
        return "No matching available slots found. Try another specialization, doctor, or date."
    lines = [
        f"{i}. **{r['date_slot']}** — Dr. {r['doctor_name'].title()} (`{r['specialization']}`)"
        for i, r in enumerate(rows[:15], 1)
    ]
    return f"{header} (showing {len(lines)}):\n\n" + "\n".join(lines)


def _run_demo_mode(prompt: str, demo_state: dict | None = None) -> tuple[str, dict]:
    """Stateful local tool router over doctor_availability.csv when no LLM API key is set."""
    state = dict(demo_state or {})
    text = prompt.strip()
    lower = text.lower()

    spec = next(
        (s for s in VALID_SPECIALIZATIONS if s in lower or s.replace("_", " ") in lower),
        "",
    )
    doctor = _match_doctor(lower)
    patient_match = re.search(r"\b(\d{5,10})\b", text)
    patient_id = patient_match.group(1) if patient_match else ""
    slots = _extract_slots(text)
    date_only_match = re.search(r"\b(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{1,2}-\d{1,2})\b", text)
    date_only = date_only_match.group(1) if date_only_match else ""

    # Detect explicit new intent
    explicit_intent = None
    if any(w in lower for w in ("reschedule", "move appointment", "change appointment")):
        explicit_intent = "reschedule"
    elif any(w in lower for w in ("cancel", "remove appointment", "delete appointment")):
        explicit_intent = "cancel"
    elif any(w in lower for w in ("book", "reserve", "make an appointment", "schedule an appointment")):
        explicit_intent = "book"
    elif ("available" in lower or "free" in lower) and doctor and slots and not state.get("intent"):
        explicit_intent = "check_slot"
    elif any(w in lower for w in ("available", "openings", "free times", "show", "find slots", "list slots")):
        explicit_intent = "slots"
    elif "slot" in lower and not state.get("intent") and not patient_id:
        explicit_intent = "slots"
    elif "doctor" in lower and spec and not slots and not patient_id:
        explicit_intent = "list_doctors"
    elif any(w in lower for w in ("what appointments", "my appointments", "appointments does")):
        explicit_intent = "patient_appointments"

    # Reset collected fields if user switches to a different explicit action
    if explicit_intent and explicit_intent != state.get("intent"):
        state = {"intent": explicit_intent}
    elif explicit_intent:
        state["intent"] = explicit_intent

    # Merge any newly extracted fields into ongoing state
    if patient_id:
        state["patient_id"] = patient_id
    if doctor:
        state["doctor"] = doctor
    if spec:
        state["spec"] = spec
    if slots:
        existing = state.get("slots", [])
        if explicit_intent == "reschedule" or state.get("intent") == "reschedule":
            merged = existing + [s for s in slots if s not in existing]
            state["slots"] = merged[-2:]
        else:
            state["slots"] = [slots[-1]]

    intent = state.get("intent")

    # If user gave patient_id + doctor + slot in one shot without an action keyword, assume booking
    if not intent and state.get("patient_id") and state.get("doctor") and state.get("slots"):
        intent = "book"
        state["intent"] = "book"

    if intent == "reschedule":
        pid = state.get("patient_id", "")
        doc = state.get("doctor", "")
        s_list = state.get("slots", [])
        if pid and doc and len(s_list) >= 2:
            res = reschedule_appointment.invoke(
                {
                    "patient_id": pid,
                    "current_date_slot": s_list[0],
                    "new_date_slot": s_list[1],
                    "doctor_name": doc,
                }
            )
            return res["message"], {}
        missing = []
        if not pid:
            missing.append("patient ID (e.g. `1000082`)")
        if not doc:
            missing.append("doctor name (e.g. `Emily Johnson`)")
        if len(s_list) < 2:
            missing.append("current slot and new slot (e.g. `5/10/2026 9:00 to 5/12/2026 10:00`)")
        return "To reschedule, please provide: " + ", ".join(missing) + ".", state

    if intent == "cancel":
        pid = state.get("patient_id", "")
        s_list = state.get("slots", [])
        if pid and s_list:
            res = cancel_appointment.invoke({"patient_id": pid, "date_slot": s_list[0]})
            return res["message"], {}
        missing = []
        if not pid:
            missing.append("patient ID (e.g. `1000082`)")
        if not s_list:
            missing.append("date & time (e.g. `5/10/2026 9:00`)")
        return "To cancel, please provide: " + ", ".join(missing) + ".", state

    if intent == "book":
        pid = state.get("patient_id", "")
        doc = state.get("doctor", "")
        s_list = state.get("slots", [])
        if pid and doc and s_list:
            avail = check_slot_availability.invoke({"doctor_name": doc, "date_slot": s_list[0]})
            if not avail.get("found"):
                alts = get_available_slots.invoke({"doctor_name": doc, "date_filter": date_only})
                alt_text = _format_slot_list(
                    alts, f"Slot `{s_list[0]}` was not found for **Dr. {doc.title()}**. Available slots"
                )
                return alt_text, {}
            if not avail.get("is_available"):
                alts = get_available_slots.invoke({"doctor_name": doc, "date_filter": date_only})
                alt_text = _format_slot_list(
                    alts,
                    f"Slot `{s_list[0]}` with **Dr. {doc.title()}** is already booked. Open alternatives",
                )
                return alt_text, {}
            res = book_appointment.invoke(
                {"patient_id": pid, "doctor_name": doc, "date_slot": s_list[0]}
            )
            return res["message"], {}
        missing = []
        if not pid:
            missing.append("patient ID (e.g. `1000082`)")
        if not doc:
            missing.append("doctor name (e.g. `Emily Johnson`)")
        if not s_list:
            missing.append("date & time (e.g. `8/8/2026 10:00`)")
        return "To complete your booking, please provide: " + ", ".join(missing) + ".", state

    if intent == "check_slot":
        avail = check_slot_availability.invoke({"doctor_name": doctor, "date_slot": slots[0]})
        if not avail.get("found"):
            return f"No slot exists for **Dr. {doctor.title()}** at `{slots[0]}`.", {}
        if avail.get("is_available"):
            return f"Yes! **{slots[0]}** with **Dr. {doctor.title()}** is available.", {}
        return f"**{slots[0]}** with **Dr. {doctor.title()}** is already booked.", {}

    if intent == "list_doctors":
        docs = list_doctors_by_specialization.invoke({"specialization": spec})
        if not docs:
            return f"No doctors found for specialization `{spec}`.", {}
        bullets = "\n".join(f"{i}. Dr. {d.title()}" for i, d in enumerate(docs, 1))
        return f"Doctors for **{spec.replace('_', ' ').title()}**:\n\n{bullets}", {}

    if intent == "patient_appointments" or (
        patient_id and ("appointment" in lower or "patient" in lower or "have" in lower or not doctor)
    ):
        appts = get_patient_appointments.invoke({"patient_id": patient_id})
        if not appts:
            return f"No appointments found for patient `{patient_id}`.", {}
        lines = [
            f"{i}. **{a['date_slot']}** — Dr. {a['doctor_name'].title()} (`{a['specialization']}`)"
            for i, a in enumerate(appts, 1)
        ]
        return f"Appointments for patient **{patient_id}**:\n\n" + "\n".join(lines), {}

    available = get_available_slots.invoke(
        {"specialization": spec, "doctor_name": doctor, "date_filter": date_only}
    )
    header = "Available slots"
    if spec:
        header += f" for **{spec.replace('_', ' ').title()}**"
    if doctor:
        header += f" with **Dr. {doctor.title()}**"
    if date_only:
        header += f" on **{date_only}**"
    return _format_slot_list(available, header), {}


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "lc_history" not in st.session_state:
        st.session_state.lc_history = []
    if "demo_state" not in st.session_state:
        st.session_state.demo_state = {}
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "selected_provider" not in st.session_state:
        st.session_state.selected_provider = _detect_default_provider()


_init_session_state()

# Sidebar configuration & live schedule summary
with st.sidebar:
    st.title("🦷 Dental Assistant")
    st.caption("LangGraph Multi-Tool Agent • Free LLM & Demo Support")

    provider = st.selectbox(
        "LLM Provider",
        options=list(PROVIDER_OPTIONS.keys()),
        format_func=lambda k: PROVIDER_OPTIONS[k],
        key="selected_provider",
    )

    if provider == "demo":
        selected_model = "local-tool-router"
        st.info(
            "**Demo Mode active** — runs directly on the schedule database with **no API key**. "
            "Switch to **Groq** or **Google Gemini** above for full free-tier AI chat."
        )
    else:
        cfg = PROVIDER_CONFIGS[provider]
        env_var = cfg["env_var"]
        env_key = get_api_key_for_provider(provider).strip()
        if env_key:
            st.success(f"`{env_var}` loaded from environment")
        else:
            st.text_input(
                f"{cfg['label']} Key",
                type="password",
                key=f"sidebar_key_{provider}",
                placeholder="Paste API key...",
                help=f"Get a key at {cfg['signup_url']}",
            )
            st.caption(f"Get an API key: [{cfg['signup_url']}]({cfg['signup_url']})")

        selected_model = st.text_input(
            "Model",
            value=cfg["default_model"],
            key=f"model_{provider}",
        )

    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.session_state.demo_state = {}
        st.rerun()

    st.divider()
    st.subheader("Quick Examples")
    examples = [
        "Show available slots for an orthodontist",
        "What appointments does patient 1000048 have?",
        "Book patient 1000082 with Emily Johnson on 8/8/2026 10:00",
        "Cancel appointment for patient 1000082 at 8/8/2026 10:00",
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

# Top-level view toggle (keeps st.chat_input pinned cleanly at the bottom)
view = st.radio(
    "View",
    ["💬 Appointment Chat", "📅 Live Schedule & Actions"],
    horizontal=True,
    label_visibility="collapsed",
)

if view == "💬 Appointment Chat":
    st.header("Dental Appointment Management System")
    st.write(
        "Ask about open slots, look up patient appointments, or book, cancel, "
        "and reschedule visits. Works immediately in **Demo Mode** or with a **free Groq / Gemini API key**."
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

        if provider == "demo":
            with st.chat_message("assistant"):
                reply, next_state = _run_demo_mode(user_prompt, st.session_state.demo_state)
                st.session_state.demo_state = next_state
                st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            api_key = _resolve_api_key(provider)
            if not api_key:
                cfg = PROVIDER_CONFIGS[provider]
                err_msg = (
                    f"Please paste your **{cfg['label']}** key in the sidebar "
                    f"(get one at {cfg['signup_url']}) — or switch **LLM Provider** to **Demo Mode**."
                )
                with st.chat_message("assistant"):
                    st.warning(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
            else:
                st.session_state.lc_history.append(HumanMessage(content=user_prompt))
                with st.chat_message("assistant"):
                    with st.spinner("Checking schedule and processing request..."):
                        try:
                            st.session_state.lc_history = sanitize_messages(
                                st.session_state.lc_history
                            )
                            graph = _get_graph(provider, api_key, selected_model, TEMPERATURE, "v3")
                            result = graph.invoke(
                                {"messages": st.session_state.lc_history},
                                config={"recursion_limit": 20},
                            )
                            final_messages = result.get("messages", [])
                            reply = _extract_reply(final_messages)
                            if final_messages:
                                st.session_state.lc_history = final_messages
                            st.markdown(reply)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": reply}
                            )
                        except Exception as exc:
                            st.session_state.lc_history.pop()
                            err_text = f"Error calling {PROVIDER_OPTIONS[provider]}: {exc}"
                            st.error(err_text)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": err_text}
                            )

else:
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

        patient_query = patient_search.strip()
        if patient_query:
            # Patient ID searches always look up booked appointments across all statuses
            filtered = filtered[filtered["patient_to_attend"] == patient_query]
            if status_filter == "Available Only":
                st.info(
                    f"Showing all booked appointments for Patient ID `{patient_query}` "
                    "(ignoring the 'Available Only' filter)."
                )
        elif status_filter == "Available Only":
            filtered = filtered[filtered["is_available"]]
        elif status_filter == "Booked Only":
            filtered = filtered[~filtered["is_available"]]

        st.caption(f"Showing {min(len(filtered), 200)} of {len(filtered):,} matching rows")
        st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Direct Appointment Actions")
        act_col1, act_col2 = st.columns(2)

        with act_col1:
            with st.form("book_form"):
                st.markdown("**Book Appointment**")
                b_pid = st.text_input("Patient ID", value="1000082")
                b_doc = st.selectbox("Doctor", VALID_DOCTORS, index=1)
                b_slot = st.text_input("Date & Time (M/D/YYYY H:MM)", value="8/8/2026 10:00")
                if st.form_submit_button("Book Slot", use_container_width=True):
                    res = book_appointment.invoke(
                        {"patient_id": b_pid, "doctor_name": b_doc, "date_slot": b_slot}
                    )
                    (st.success if res["success"] else st.error)(res["message"])

        with act_col2:
            with st.form("cancel_form"):
                st.markdown("**Cancel Appointment**")
                c_pid = st.text_input("Patient ID", value="1000082", key="cancel_pid")
                c_slot = st.text_input(
                    "Date & Time (M/D/YYYY H:MM)",
                    value="8/8/2026 10:00",
                    key="cancel_slot",
                )
                if st.form_submit_button("Cancel Slot", use_container_width=True):
                    res = cancel_appointment.invoke({"patient_id": c_pid, "date_slot": c_slot})
                    (st.success if res["success"] else st.error)(res["message"])
    except Exception as exc:
        st.error(f"Failed to load schedule data: {exc}")
