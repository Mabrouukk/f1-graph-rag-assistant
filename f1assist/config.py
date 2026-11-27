"""Configuration: everything secret comes from the environment or a git-ignored .env file."""
import os
from dataclasses import dataclass
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
LOG_DIR = os.path.join(ROOT, "logs")

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:  # pragma: no cover
    pass

# Models compared in the LLM layer (all on the Groq free tier, OpenAI-compatible API).
# Three families and three sizes: OpenAI gpt-oss (20B, 120B), Alibaba Qwen (27B), SDAIA ALLaM (7B).
LLM_MODELS = {
    "openai/gpt-oss-20b": {"family": "OpenAI gpt-oss", "size": "20B (MoE, 3.6B active)"},
    "openai/gpt-oss-120b": {"family": "OpenAI gpt-oss", "size": "120B (MoE, 5.1B active)"},
    "qwen/qwen3.8-27b": {"family": "Alibaba Qwen", "size": "27B"},
    "allam-2-7b": {"family": "SDAIA ALLaM", "size": "7B"},
}
# Evaluation (eval/results/llm_summary_v*.csv): the 7B model copies entities from few-shot examples, so it is
# always prompted zero-shot; the larger models use the few-shot prompt.
ZERO_SHOT_MODELS = {"allam-2-7b"}
DEFAULT_MODEL_A = "openai/gpt-oss-20b"
DEFAULT_MODEL_B = "qwen/qwen3.8-27b"


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str | None
    groq_api_key: str | None
    llm_base_url: str


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings(
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=os.getenv("NEO4J_USERNAME", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
        neo4j_database=os.getenv("NEO4J_DATABASE") or None,
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    )


def kaggle_dir() -> str:
    """Folder with the Kaggle F1 dataset, version 24 (the files Milestone 1 used)."""
    env = os.getenv("F1_DATA_DIR")
    if env and os.path.exists(os.path.join(env, "races.csv")):
        return env
    import kagglehub
    return kagglehub.dataset_download("rohanrao/formula-1-world-championship-1950-2020/versions/24")
