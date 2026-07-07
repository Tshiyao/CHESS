import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain.schema.document import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    api_key = os.getenv("SCNET_API_KEY")
    base_url = os.getenv("SCNET_EMBEDDING_BASE_URL")
    model = os.getenv("SCNET_EMBEDDING_MODEL")

    if not api_key:
        logging.error("SCNET_API_KEY is not set in .env")
        return 1

    embedding_function = OpenAIEmbeddings(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
        chunk_size=16,
        max_retries=1,
        request_timeout=60,
    )

    docs = [
        Document(
            page_content="singer name",
            metadata={
                "table_name": "singer",
                "original_column_name": "name",
                "column_name": "name",
                "column_description": "The name of the singer",
                "value_description": "",
            },
        ),
        Document(
            page_content="album title",
            metadata={
                "table_name": "album",
                "original_column_name": "title",
                "column_name": "title",
                "column_description": "The title of the album",
                "value_description": "",
            },
        ),
    ]

    persist_dir = Path(tempfile.mkdtemp(prefix="chess_chroma_test_"))
    logging.info("Embedding base_url=%s", base_url)
    logging.info("Embedding model=%s", model)
    logging.info("Temporary Chroma directory=%s", persist_dir)

    try:
        logging.info("Step 1: embed_query health check")
        probe = embedding_function.embed_query("embedding health check")
        logging.info("Step 1 OK: dimension=%s", len(probe))

        logging.info("Step 2: embed_documents small batch")
        vectors = embedding_function.embed_documents([doc.page_content for doc in docs])
        logging.info("Step 2 OK: vectors=%s, dimension=%s", len(vectors), len(vectors[0]) if vectors else 0)

        logging.info("Step 3: Chroma.from_documents")
        vector_db = Chroma.from_documents(
            docs,
            embedding_function,
            persist_directory=str(persist_dir),
        )
        count = vector_db._collection.count()
        logging.info("Step 3 OK: Chroma collection count=%s", count)

        logging.info("Step 4: similarity_search_with_score")
        results = vector_db.similarity_search_with_score("singer", k=2)
        logging.info("Step 4 OK: results=%s", len(results))
        for doc, score in results:
            logging.info("Result: score=%s metadata=%s content=%r", score, doc.metadata, doc.page_content)

        logging.info("SUCCESS: embedding + Chroma write + Chroma query all worked.")
        return 0
    except Exception as exc:
        logging.exception("FAILED: %s: %s", type(exc).__name__, exc)
        return 1
    finally:
        shutil.rmtree(persist_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
