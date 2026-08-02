from openai import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from app.config import settings


class OpenAIClient:
    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model_name: str = settings.MODEL_NAME
        self.temperature: float = settings.TEMPERATURE

    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            )
        except AuthenticationError as exc:
            raise RuntimeError("OpenAI authentication failed. Check OPENAI_API_KEY in .env.") from exc
        except RateLimitError as exc:
            raise RuntimeError(
                "OpenAI quota/rate limit reached. Check billing, quota, or try again later."
            ) from exc
        except BadRequestError as exc:
            raise RuntimeError(f"OpenAI request is invalid: {exc}") from exc
        except APIConnectionError as exc:
            raise RuntimeError("OpenAI connection failed. Check your internet/network settings.") from exc
        except OpenAIError as exc:
            raise RuntimeError(f"OpenAI request failed: {exc}") from exc

        content = response.choices[0].message.content
        return content or ""
