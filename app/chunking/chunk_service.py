class ChunkService:
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 100,
    ) -> list[str]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        words = text.split()
        chunks: list[str] = []

        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)

        return chunks
