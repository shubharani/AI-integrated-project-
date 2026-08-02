# Configuration values for the AI-integrated project.
from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""

    MODEL_NAME: str = "gpt-4o-mini"
    EMBEDDING_MODEL_NAME: str = "gemini-embedding-001"
    CHROMA_DB_PATH: str = "./chroma_data"

    TEMPERATURE: float = 0.2

    REDIS_URL: str = ""
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str = ""
    REDIS_DECODE_RESPONSES: bool = True
    REDIS_SOCKET_TIMEOUT: float = 5.0
    REDIS_SOCKET_CONNECT_TIMEOUT: float = 5.0

    class Config:
        env_file = ".env"


settings = Settings()