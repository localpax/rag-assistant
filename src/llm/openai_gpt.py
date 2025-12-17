from openai import OpenAI
from src.llm.base import BaseLLM
from config import Config

class OpenAIGPT(BaseLLM):
    """
    Implementation for OpenAI-compatible APIs (like CometAPI).
    """
    def __init__(self):
        print(f"🔄 Initializing OpenAI-compatible LLM (Model: {Config.OPENAI_MODEL_NAME})")
        
        self.client = OpenAI(
            api_key=Config.OPENAI_API_KEY,
            base_url=getattr(Config, 'OPENAI_BASE_URL', None) # Use getattr to be safe if not defined
        )
        self.model = Config.OPENAI_MODEL_NAME

    def generate(self, prompt: str) -> str:
        """
        Generates a response using the OpenAI-compatible API.
        """
        messages = [
            {"role": "system", "content": "You are a helpful and knowledgeable AI assistant. Answer based on the provided context."},
            {"role": "user", "content": prompt}
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=800,
                temperature=0.3
            )
            
            if not response or not response.choices:
                print(f"⚠️ Empty response from API: {response}")
                return "Error: The API returned an empty response."

            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ API Error: {e}")
            return f"Error generating response: {str(e)}"

    def stream(self, prompt: str):
        """
        Generates a response in streaming mode.
        """
        messages = [
            {"role": "system", "content": "You are a helpful and knowledgeable AI assistant. Answer based on the provided context."},
            {"role": "user", "content": prompt}
        ]

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=800,
                temperature=0.3,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            print(f"❌ Stream Error: {e}")
            yield f"Error generating response: {str(e)}"
