import math


class SimilarityService:
    def cosine_similarity(
        self,
        vector1: list[float],
        vector2: list[float],
    ) -> float:
        if not vector1 or not vector2:
            raise ValueError("Vectors must not be empty")

        if len(vector1) != len(vector2):
            raise ValueError("Vectors must have the same length")

        dot_product = sum(v1 * v2 for v1, v2 in zip(vector1, vector2))
        norm1 = math.sqrt(sum(v * v for v in vector1))
        norm2 = math.sqrt(sum(v * v for v in vector2))

        if math.isclose(norm1, 0.0) or math.isclose(norm2, 0.0):
            raise ValueError("Vectors must not be all zeros")

        return dot_product / (norm1 * norm2)
