from abc import ABC, abstractmethod

class BaseLLM(ABC):
    """
    Abstract class that defines the common interface for all LLM models.
    Pattern: Strategy.
    """
    
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Generates a textual response given a prompt.
        Must return a clean string.
        """
        pass
    
    @abstractmethod
    def stream(self, prompt: str):
        """
        (Optional) Generates a response in streaming mode.
        """
        pass