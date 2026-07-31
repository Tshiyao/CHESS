import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=True)

    api_key = os.getenv("SCNET_API_KEY")
    base_url = os.getenv("SCNET_EMBEDDING_BASE_URL")
    model = os.getenv("SCNET_EMBEDDING_MODEL")

    if not api_key:
        print("ERROR: SCNET_API_KEY is not set in .env")
        return 1

    embeddings = OpenAIEmbeddings(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
    )

    texts = [
        "embedding health check",
        "Which singer has the most albums?",
        "Find the total revenue by customer.",
    ]

    print(f"Embedding provider base_url: {base_url}")
    print(f"Embedding model: {model}")
    print(f"Input texts: {len(texts)}")

    try:
        vectors = embeddings.embed_documents(texts)
    except Exception as exc:
        print(f"ERROR: embedding request failed: {type(exc).__name__}: {exc}")
        return 1

    if not vectors:
        print("ERROR: embedding request returned no vectors")
        return 1

    dimensions = {len(vector) for vector in vectors}
    print(f"Returned vectors: {len(vectors)}")
    print(f"Vector dimensions: {sorted(dimensions)}")

    if len(dimensions) != 1:
        print("ERROR: returned vectors have inconsistent dimensions")
        return 1

    first_norm = np.linalg.norm(vectors[0])
    similarity = float(np.dot(vectors[1], vectors[2]) / (np.linalg.norm(vectors[1]) * np.linalg.norm(vectors[2])))
    print(f"First vector norm: {first_norm:.6f}")
    print(f"Cosine similarity sample: {similarity:.6f}")
    print("SUCCESS: embedding call completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
