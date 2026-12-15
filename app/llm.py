from functools import lru_cache
import importlib

from app import config


def _load_module(module_name: str, package_name: str):
    """
    延迟导入 LangChain 相关包。
    这样即使当前解释器还没安装依赖，import app.llm 也不会报错；
    只有真正调用 get_llm() 时才会给出清晰的安装提示。
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"缺少依赖 {package_name}。\n"
            "请在项目根目录执行：\n"
            "python -m pip install -r requirements.txt"
        ) from exc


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
        ollama = _load_module("langchain_ollama", "langchain-ollama")
        return ollama.ChatOllama(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0,
        )

    if config.LLM_PROVIDER == "deepseek":
        if not config.DEEPSEEK_API_KEY:
            raise RuntimeError(
                "DEEPSEEK_API_KEY 为空。请在项目根目录的 .env 里填写 API Key。"
            )
        openai = _load_module("langchain_openai", "langchain-openai")
        return openai.ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
            temperature=0,
        )

    raise RuntimeError(
        f"不支持的 LLM_PROVIDER={config.LLM_PROVIDER!r}，"
        "请填 deepseek 或 ollama。"
    )
