import os
from pathlib import Path
import logging
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain.schema.document import Document
from langchain_openai import OpenAIEmbeddings
from langchain_google_vertexai import VertexAIEmbeddings
from google.oauth2 import service_account
from google.cloud import aiplatform
import vertexai

from database_utils.db_catalog.csv_utils import load_tables_description
from database_utils.db_info import get_db_schema


load_dotenv(override=True)

GCP_PROJECT = os.getenv("GCP_PROJECT")
GCP_REGION = os.getenv("GCP_REGION")
GCP_CREDENTIALS = os.getenv("GCP_CREDENTIALS")

if GCP_CREDENTIALS and GCP_PROJECT and GCP_REGION:
    aiplatform.init(
    project=GCP_PROJECT,
    location=GCP_REGION,
    credentials=service_account.Credentials.from_service_account_file(GCP_CREDENTIALS)
    )
    vertexai.init(project=GCP_PROJECT, location=GCP_REGION, credentials=service_account.Credentials.from_service_account_file(GCP_CREDENTIALS))


# EMBEDDING_FUNCTION = VertexAIEmbeddings(model_name="text-embedding-004")#OpenAIEmbeddings(model="text-embedding-3-large")
# EMBEDDING_FUNCTION = OpenAIEmbeddings(model="text-embedding-3-large")



SCNET_EMBEDDING_API_KEY = os.getenv("SCNET_EMBEDDING_API_KEY", "")
SCNET_EMBEDDING_BASE_URL = os.getenv("SCNET_EMBEDDING_BASE_URL", "http://0.0.0.0:10304/v1")
SCNET_EMBEDDING_MODEL = os.getenv("SCNET_EMBEDDING_MODEL", "Qwen3-8B")

EMBEDDING_FUNCTION = OpenAIEmbeddings(
    model=SCNET_EMBEDDING_MODEL,
    openai_api_key=SCNET_EMBEDDING_API_KEY,
    openai_api_base=SCNET_EMBEDDING_BASE_URL,
)



def _progress(message: str) -> None:
    # logging.info(message)
    print(message, flush=True)


def _embedding_name() -> str:
    model_name = getattr(EMBEDDING_FUNCTION, "model", None) or getattr(EMBEDDING_FUNCTION, "model_name", None)
    if model_name:
        return f"{EMBEDDING_FUNCTION.__class__.__name__}({model_name})"
    return EMBEDDING_FUNCTION.__class__.__name__



def make_db_context_vec_db(db_directory_path: str, **kwargs) -> None:
    """
    Creates a context vector database for the specified database directory.

    Args:
        db_directory_path (str): The path to the database directory.
        **kwargs: Additional keyword arguments, including:
            - use_value_description (bool): Whether to include value descriptions (default is True).
    """
    db_id = Path(db_directory_path).name

    table_description = load_tables_description(db_directory_path, kwargs.get("use_value_description", True))
    docs = []
    
    for table_name, columns in table_description.items():
        for column_name, column_info in columns.items():
            metadata = {
                "table_name": table_name,
                "original_column_name": column_name,
                "column_name": column_info.get('column_name', ''),
                "column_description": column_info.get('column_description', ''),
                "value_description": column_info.get('value_description', '') if kwargs.get("use_value_description", True) else ""
            }
            for key in ['column_name', 'column_description', 'value_description']:
                if column_info.get(key, '').strip():
                    docs.append(Document(page_content=column_info[key], metadata=metadata))
    
    if not docs:
        sqlite_path = Path(db_directory_path) / f"{db_id}.sqlite"
        _progress(f"No catalog descriptions found for {db_id}; falling back to SQLite schema at {sqlite_path}")
        schema = get_db_schema(str(sqlite_path))
        for table_name, columns in schema.items():
            for column_name in columns:
                docs.append(Document(
                    page_content=f"{table_name}.{column_name}",
                    metadata={
                        "table_name": table_name,
                        "original_column_name": column_name,
                        "column_name": column_name,
                        "column_description": "",
                        "value_description": ""
                    }
                ))
    
    _progress(f"Creating context vector database for {db_id}")
    _progress(f"Embedding function: {_embedding_name()}")
    _progress(f"Documents to embed for {db_id}: {len(docs)}")
    if not docs:
        raise ValueError(f"No documents to embed for {db_id}. Check database_description CSVs and SQLite schema.")
    
    
    
    logging.info(f"Creating context vector database for {db_id}")
    vector_db_path = Path(db_directory_path) / "context_vector_db"

    if vector_db_path.exists():
        os.system(f"rm -r {vector_db_path}")

    vector_db_path.mkdir(exist_ok=True)

    logging.info(f"Embedding function: {_embedding_name()}")
    logging.info(f"Documents to embed for {db_id}: {len(docs)}")

    probe_embedding = EMBEDDING_FUNCTION.embed_query("embedding health check")
    logging.info(f"Embedding health check succeeded for {db_id}; dimension={len(probe_embedding)}")

    _progress(f"Embedding health check succeeded for {db_id}; dimension={len(probe_embedding)}")
    _progress(f"Starting Chroma.from_documents for {db_id}")

    vector_db = Chroma.from_documents(docs, EMBEDDING_FUNCTION, persist_directory=str(vector_db_path))
    
    
    _progress(f"Finished Chroma.from_documents for {db_id}")



    collection_count = vector_db._collection.count()
    logging.info(f"Chroma persisted {collection_count} documents for {db_id}")

    logging.info(f"Context vector database created at {vector_db_path}")
