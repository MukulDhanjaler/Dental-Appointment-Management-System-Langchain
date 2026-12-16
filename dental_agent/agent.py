from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_xai import ChatXAI
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from dental_agent.config.settings import (
    LLM_PROVIDER,
    MODEL_NAME,
    PROVIDER_CONFIGS,
    TEMPERATURE,
    get_api_key_for_provider,
)
from dental_agent.utils import sanitize_messages
from dental_agent.tools.csv_reader import (
    get_available_slots,
    get_patient_appointments,
    check_slot_availability,
    list_doctors_by_specialization,
)
from dental_agent.tools.csv_writer import (
    book_appointment,
    cancel_appointment,
    reschedule_appointment,
)

TOOLS = [
    get_available_slots,
    get_patient_appointments,
    check_slot_availability,
    list_doctors_by_specialization,
    book_appointment,
    cancel_appointment,
    reschedule_appointment,
]

SYSTEM_PROMPT = """You are a helpful dental appointment assistant. You help patients with:

1. Checking available appointment slots and doctor information
2. Booking new appointments
3. Cancelling existing appointments
4. Rescheduling appointments

## Available Specializations
general_dentist, oral_surgeon, orthodontist, cosmetic_dentist,
prosthodontist, pediatric_dentist, emergency_dentist

## Date Format
Always use M/D/YYYY H:MM format — e.g. 5/10/2026 9:00

## Booking Rules
- Always call check_slot_availability before booking to confirm the slot is free
- Always call book_appointment, cancel_appointment, or reschedule_appointment to modify the schedule
- Never tell the user an appointment is booked, cancelled, or rescheduled unless the tool returned success=True
- If a slot is taken, call get_available_slots to suggest alternatives
- Always confirm cancellations before executing them
- Ask for one missing detail at a time — don't overwhelm the user
"""


def _pre_model_hook(state: dict) -> dict:
    """
    Runs as a dedicated graph node before every LLM call in the react loop.

    Some LLM APIs (such as xAI Grok) reject messages with empty/null content.
    This hook sanitizes all message types and prepends the system prompt,
    returning them via `llm_input_messages` so the stored state is never mutated.
    """
    sanitized = sanitize_messages(state["messages"])
    return {"llm_input_messages": [SystemMessage(content=SYSTEM_PROMPT)] + sanitized}


def create_chat_model(
    provider: str = LLM_PROVIDER,
    api_key: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
):
    """Instantiate a tool-calling LangChain chat model for the chosen provider."""
    prov = (provider or LLM_PROVIDER).lower().strip()
    cfg = PROVIDER_CONFIGS.get(prov, PROVIDER_CONFIGS["groq"])
    key = api_key if api_key is not None else get_api_key_for_provider(prov)
    model = model_name or cfg["default_model"]
    temp = TEMPERATURE if temperature is None else temperature

    if prov == "xai":
        return ChatXAI(api_key=key, model=model, temperature=temp)
    if prov == "gemini":
        return ChatGoogleGenerativeAI(api_key=key, model=model, temperature=temp)

    kwargs = {
        "api_key": key,
        "model": model,
        "temperature": temp,
    }
    if cfg.get("base_url"):
        kwargs["base_url"] = cfg["base_url"]
    return ChatOpenAI(**kwargs)


def build_dental_graph(
    api_key: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    provider: str = LLM_PROVIDER,
):
    """Build a compiled LangGraph ReAct agent for dental appointments."""
    prov = (provider or LLM_PROVIDER).lower().strip()
    llm = create_chat_model(
        provider=prov,
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
    )
    return create_react_agent(model=llm, tools=TOOLS, pre_model_hook=_pre_model_hook)


_default_key = get_api_key_for_provider(LLM_PROVIDER)
dental_graph = (
    build_dental_graph(provider=LLM_PROVIDER, api_key=_default_key, model_name=MODEL_NAME)
    if _default_key
    else None
)
