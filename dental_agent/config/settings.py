import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root
CSV_PATH = str(BASE_DIR / "doctor_availability.csv")

PROVIDER_CONFIGS = {
    "groq": {
        "label": "Groq (Free API Key)",
        "env_var": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "signup_url": "https://console.groq.com/keys",
    },
    "gemini": {
        "label": "Google Gemini (Free API Key)",
        "env_var": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
        "signup_url": "https://aistudio.google.com/apikey",
    },
    "openrouter": {
        "label": "OpenRouter (Free Models)",
        "env_var": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "signup_url": "https://openrouter.ai/keys",
    },
    "openai": {
        "label": "OpenAI",
        "env_var": "OPENAI_API_KEY",
        "base_url": None,
        "default_model": "gpt-4o-mini",
        "signup_url": "https://platform.openai.com/api-keys",
    },
    "xai": {
        "label": "xAI Grok",
        "env_var": "XAI_API_KEY",
        "base_url": None,
        "default_model": "grok-4",
        "signup_url": "https://console.x.ai/",
    },
}

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower().strip()
XAI_API_KEY = os.getenv("XAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    PROVIDER_CONFIGS.get(LLM_PROVIDER, PROVIDER_CONFIGS["groq"])["default_model"],
)
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))


def get_api_key_for_provider(provider: str) -> str:
    """Return the API key from environment variables for a given provider."""
    cfg = PROVIDER_CONFIGS.get(provider.lower().strip(), {})
    env_var = cfg.get("env_var", "")
    if provider == "gemini":
        return os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    return os.getenv(env_var, "") if env_var else ""


def get_xai_api_key() -> str:
    """Return the current xAI API key from the environment."""
    return os.getenv("XAI_API_KEY", XAI_API_KEY)


VALID_SPECIALIZATIONS = [
    "general_dentist",
    "oral_surgeon",
    "orthodontist",
    "cosmetic_dentist",
    "prosthodontist",
    "pediatric_dentist",
    "emergency_dentist",
]

VALID_DOCTORS = [
    "john doe",
    "emily johnson",
    "sarah wilson",
    "jane smith",
    "michael green",
    "robert martinez",
    "lisa brown",
    "susan davis",
    "daniel miller",
    "kevin anderson",
]

DATE_FORMAT = "%m/%d/%Y %H:%M"
