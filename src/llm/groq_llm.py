from groq import Groq
from src.llm.base import BaseLLM
from config import Config

class GroqLLM(BaseLLM):
    """
    Implementation for Groq API.
    Groq provides ultra-fast inference for open-source models like Llama, Mixtral, and Gemma.
    """
    def __init__(self):
        print(f"🔄 Initializing Groq LLM (Model: {Config.GROQ_MODEL_NAME})")
        
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.model = Config.GROQ_MODEL_NAME

    def generate(self, prompt: str) -> str:
        """
        Generates a response using the Groq API.
        """
        messages = [
            {"role": "system", "content": "You are a helpful and knowledgeable AI assistant. Answer based on the provided context."},
            {"role": "user", "content": prompt}
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1024,
                temperature=0.3,
                top_p=1,
                stream=False,
                stop=None
            )
            
            if not response or not response.choices:
                print(f"⚠️ Empty response from Groq API: {response}")
                return "Error: The API returned an empty response."

            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ Groq API Error: {e}")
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
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1024,
                temperature=0.3,
                top_p=1,
                stream=True,
                stop=None
            )
            
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            print(f"❌ Groq Stream Error: {e}")
            yield f"Error generating response: {str(e)}"
