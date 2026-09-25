import os

from ..utils.config_utils import BaseConfig

from .openai_gpt import CacheOpenAI
from .base import BaseLLM


def _get_llm_class(config: BaseConfig):
    """Create the OpenAI-compatible backend used by CompassRAG."""
    if (config.llm_base_url and "localhost" in config.llm_base_url
            and not os.getenv("OPENAI_API_KEY")):
        os.environ["OPENAI_API_KEY"] = "sk-local"
    return CacheOpenAI.from_config(config)
    
