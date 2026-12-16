from functools import lru_cache

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app import config


@lru_cache(maxsize=1)
def get_llm():
    """
    根据 .env 创建 LLM：
    - LLM_PROVIDER=deepseek：使用 DeepSeek 的 OpenAI 兼容接口
    - LLM_PROVIDER=ollama：使用本地 Ollama
    """
    if not config.LLM_MODEL:
        raise RuntimeError(
            "LLM_MODEL 为空。请在项目根目录的 .env 里填写模型名，"
            "例如 LLM_MODEL=deepseek-chat，或 LLM_MODEL=qwen3:8b。"
        )

    if config.LLM_PROVIDER == "ollama":
        return ChatOllama(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0,
        )

    if config.LLM_PROVIDER == "deepseek":
        if not config.DEEPSEEK_API_KEY:
            raise RuntimeError(
                "DEEPSEEK_API_KEY 为空。请在项目根目录的 .env 里填写 API Key。"
            )
        return ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
            temperature=0,
        )

    raise RuntimeError(
        f"不支持的 LLM_PROVIDER={config.LLM_PROVIDER!r}，"
        "请填 deepseek 或 ollama。"
    )
