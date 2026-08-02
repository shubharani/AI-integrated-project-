import time

from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError, ServerError

from app.config import settings


class GeminiClient:
    def __init__(self) -> None:
        self.api_key: str = settings.GEMINI_API_KEY
        self.model_name: str = settings.MODEL_NAME
        self.temperature: float = settings.TEMPERATURE
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful assistant.",
    ) -> str:
        if self.client is None:
            raise RuntimeError("Gemini API key is missing. Set GEMINI_API_KEY in .env.")

        response = None
        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=self.temperature,
                    ),
                )
                break
            except ServerError as exc:
                if attempt == 2:
                    raise RuntimeError(
                        "Gemini service is temporarily overloaded (503). Please try again shortly."
                    ) from exc

                time.sleep(1.0 * (attempt + 1))
            except ClientError as exc:
                raise RuntimeError(f"Gemini request is invalid: {exc}") from exc
            except APIError as exc:
                raise RuntimeError(f"Gemini API error: {exc}") from exc
            except Exception as exc:
                raise RuntimeError("Gemini request failed unexpectedly.") from exc

        if response is None:
            raise RuntimeError("Gemini request failed unexpectedly.")

        return response.text or ""
