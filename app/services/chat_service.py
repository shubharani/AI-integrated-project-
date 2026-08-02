from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


class ChatService:
    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def get_answer(self, question: str) -> str:
        return self.llm_client.generate(question)
