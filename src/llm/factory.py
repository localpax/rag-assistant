from src.llm.base import BaseLLM
from src.llm.local_llm import LocalLLM
from src.llm.openai_gpt import OpenAIGPT
from src.llm.groq_llm import GroqLLM
from config import Config

def get_llm_backend() -> BaseLLM:
    """
    Factory Method: Returns the configured instance of the LLM
    based on environment variables.
    """
    provider = Config.LLM_PROVIDER.lower()

    if provider == "local":
        return LocalLLM()
    
    elif provider == "openai":
        return OpenAIGPT()
    
    elif provider == "groq":
        return GroqLLM()
    
    elif provider == "google":
         # return GoogleGemini()
         raise NotImplementedError("Google provider is not yet enabled in this demo.")
    
    else:
        raise ValueError(f"LLM provider '{provider}' is not supported.")