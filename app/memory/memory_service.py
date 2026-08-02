from typing import Dict, List


class MemoryService:
    def __init__(self) -> None:
        self._messages: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def get_messages(self) -> List[Dict[str, str]]:
        return [message.copy() for message in self._messages]

    def clear_memory(self) -> None:
        self._messages.clear()
