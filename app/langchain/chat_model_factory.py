from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings


def build_gemini_chat_model() -> BaseChatModel:
    """Build a LangChain Gemini chat model from application settings.

    Returns a :class:`BaseChatModel` so consumers depend only on the LangChain
    abstraction, not on the concrete Gemini integration (Dependency Inversion).

    Raises:
        RuntimeError: If no Gemini API key is configured.
    """
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("Gemini API key is missing. Set GEMINI_API_KEY in .env.")

    return ChatGoogleGenerativeAI(
        model=settings.MODEL_NAME,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=settings.TEMPERATURE,
    )
