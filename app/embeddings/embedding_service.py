from google import genai
from google.genai.errors import APIError, ClientError, ServerError

from app.config import settings


class EmbeddingService:
    def __init__(self) -> None:
        self.api_key: str = settings.GEMINI_API_KEY
        self.embedding_model_name: str = settings.EMBEDDING_MODEL_NAME
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    def generate_embedding(self, text: str) -> list[float]:
        if self.client is None:
            raise RuntimeError("Gemini API key is missing. Set GEMINI_API_KEY in .env.")

        try:
            response = self.client.models.embed_content(
                model=self.embedding_model_name,
                contents=text,
            )
        except ClientError as exc:
            raise RuntimeError(f"Gemini embedding request is invalid: {exc}") from exc
        except ServerError as exc:
            raise RuntimeError("Gemini embedding service error. Please try again later.") from exc
        except APIError as exc:
            raise RuntimeError(f"Gemini embedding API error: {exc}") from exc
        except Exception as exc:
            raise RuntimeError("Gemini embedding request failed unexpectedly.") from exc

        if not response.embeddings or response.embeddings[0].values is None:
            raise RuntimeError("Gemini embedding response was empty.")

        return response.embeddings[0].values
