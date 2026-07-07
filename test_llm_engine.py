import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


PROJECT_ROOT = Path(__file__).resolve().parents[0]
SRC_ROOT = PROJECT_ROOT / "src"
print("src root:", SRC_ROOT)
sys.path.insert(0, str(SRC_ROOT))

from llm.engine_configs import ENGINE_CONFIGS
from llm.models import call_engine, call_llm_chain, get_llm_chain


def mask_secret(value: str | None) -> str:
    if not value:
        return "<empty>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Test one CHESS LLM engine through src/llm/models.py.")
    parser.add_argument("--engine", default=os.getenv("TEST_LLM_ENGINE", "glm-z1"), help="Engine key in ENGINE_CONFIGS.")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--base_uri", default=None, help="Optional base URI passed to get_llm_chain(). Do not include /v1 unless your config expects it.")
    parser.add_argument("--message", default="请只回答 OK，用来测试大模型接口是否连通。")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)

    logging.info("Project root: %s", PROJECT_ROOT)
    logging.info("Testing engine: %s", args.engine)
    logging.info("SCNET_API_KEY: %s", mask_secret(os.getenv("SCNET_API_KEY")))
    logging.info("SCNET_LLM_BASE_URL: %s", os.getenv("SCNET_LLM_BASE_URL"))
    logging.info("SCNET_LLM_MODEL: %s", os.getenv("SCNET_LLM_MODEL"))

    if args.engine not in ENGINE_CONFIGS:
        logging.error("Engine %r is not in ENGINE_CONFIGS.", args.engine)
        logging.error("Available engines: %s", ", ".join(sorted(ENGINE_CONFIGS.keys())))
        return 1

    config = ENGINE_CONFIGS[args.engine]
    params = config.get("params", {})
    logging.info("Engine constructor: %s", config["constructor"].__name__)
    logging.info("Configured model: %s", params.get("model"))
    logging.info("Configured base URL: %s", params.get("openai_api_base") or params.get("base_url"))

    try:
        logging.info("Step 1: get_llm_chain()")
        engine = get_llm_chain(args.engine, temperature=args.temperature, base_uri=args.base_uri)
        logging.info("Step 1 OK: engine object created: %s", engine.__class__.__name__)

        logging.info("Step 2: call_engine()")
        response = call_engine(args.message, engine, max_attempts=1)
        logging.info("Step 2 OK: response=%r", response)

        logging.info("Step 3: call_llm_chain() with ChatPromptTemplate + StrOutputParser")
        prompt = ChatPromptTemplate.from_messages([
            ("human", "请把下面的词原样返回，不要解释：{word}")
        ])
        parsed = call_llm_chain(
            prompt=prompt,
            engine=engine,
            parser=StrOutputParser(),
            request_kwargs={"word": "CHESS_LLM_TEST_OK"},
            step=0,
            max_attempts=1,
        )
        logging.info("Step 3 OK: parsed=%r", parsed)
    except Exception as exc:
        logging.exception("FAILED: %s: %s", type(exc).__name__, exc)
        return 1

    logging.info("SUCCESS: engine %r works through llm.models.", args.engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())