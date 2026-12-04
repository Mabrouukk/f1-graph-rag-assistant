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
# Grounded-answer prompt version per model (eval/results/llm_summary_v2.csv, llm_summary_v3.csv): v2 for the larger
# models; v3 (placeholders instead of example names, which the 7B model copied) for allam-2-7b.
PROMPT_VERSION = {"allam-2-7b": 3}
DEFAULT_PROMPT_VERSION = 2
# Explanation prompt per model (eval/results/explanations_summary.csv, 7 cases x 4 prompt versions): among the
# plain-language prompts (v2-v4), v4 (graph facts as sentences, rules on fact meaning and UP/DOWN) gives the 20B and
# Qwen models their best SHAP recall with every number grounded; the 120B and 7B models keep v3 (v4 lowered the 120B's
# recall and the 7B's grounding).
EXPLAIN_PROMPT_VERSION = {"openai/gpt-oss-120b": 3, "allam-2-7b": 3, "openai/gpt-oss-20b": 4, "qwen/qwen3.8-27b": 4}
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
