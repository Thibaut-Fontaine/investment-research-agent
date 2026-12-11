import os

from app.core.config import Settings


def configure_tracing(settings: Settings) -> None:
    """Enable LangSmith tracing when explicitly configured.

    Tracing is optional: the app is fully functional without a LangSmith
    account. Keys are read from the environment, never hardcoded.
    """
    if not settings.langsmith_tracing:
        return
    if not settings.langsmith_api_key:
        return
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
