import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[0]
SRC_ROOT = PROJECT_ROOT / "src"
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"SRC_ROOT: {SRC_ROOT}")
sys.path.insert(0, str(SRC_ROOT))

from database_utils.db_catalog.preprocess import make_db_context_vec_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify context_vector_db for one database directory.")
    parser.add_argument("--db_directory_path", required=True, help="Path to one database directory, e.g. data/dev/dev_databases/california_schools")
    parser.add_argument("--use_value_description", action="store_true", help="Include value descriptions from database catalog CSVs.")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )

    db_directory_path = Path(args.db_directory_path)
    if not db_directory_path.exists():
        logging.error("Database directory does not exist: %s", db_directory_path)
        return 1

    logging.info("Testing context vector DB creation for: %s", db_directory_path)
    try:
        make_db_context_vec_db(
            str(db_directory_path),
            use_value_description=args.use_value_description,
        )
    except Exception as exc:
        logging.exception("FAILED while creating context vector DB: %s: %s", type(exc).__name__, exc)
        return 1

    vector_db_path = db_directory_path / "context_vector_db"
    chroma_file = vector_db_path / "chroma.sqlite3"
    if not chroma_file.exists():
        logging.error("context_vector_db was not created correctly; missing %s", chroma_file)
        return 1

    logging.info("SUCCESS: context_vector_db exists at %s", vector_db_path)
    logging.info("Debug run finished after one database.")
    return 0


if __name__ == "__main__":
    sys.exit(main())


"""
python test_context_vector_db.py   --db_directory_path /root/spider/database/academic

"""