import os
import gc
from llama_cpp import Llama
from src.llm.base import BaseLLM  # Base class for LLM implementations
from config import Config  # Configuration file for model settings

class LocalLLM(BaseLLM):
    """
    A concrete implementation for local GGUF models (Gemma, Llama, Mistral)
    using the optimized llama.cpp library.
    """
    def __init__(self):
        self._clean_gpu_memory()
        model_path = str(Config.LOCAL_MODEL_PATH)
        
        # Extract model name from path for display
        self.model = os.path.basename(model_path)
        
        print(f"🔄 Initializing Local LLM from: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Ensure the .gguf file is downloaded in the models/ directory."
            )

        try:
            # Model initialization - Direct GPU loading
            # n_gpu_layers=-1 loads all model layers directly onto the GPU if sufficient VRAM is available.
            # For a 2B/3B quantized model (Q4_K_M) with 4GB VRAM, full GPU offloading is the optimal configuration.
            # This approach minimizes CPU-GPU data transfer overhead and maximizes inference performance.
            print(f"🔧 Loading model with n_gpu_layers={Config.MODEL_N_GPU_LAYERS}")
            self.llm = Llama(
                model_path=model_path,
                n_ctx=Config.MODEL_N_CTX,
                n_gpu_layers=Config.MODEL_N_GPU_LAYERS,
                verbose=False,  # Enable verbose output to see GPU layer loading details
                chat_format="gemma"  # Or 'gemma', helps the model understand roles
            )
            
            # Alternative approach: CPU initialization with subsequent GPU transfer (currently commented out)
            # This two-stage loading pattern can be useful when dealing with memory constraints or
            # when the model needs to be loaded incrementally to prevent OOM errors.
            # However, it introduces additional overhead and is unnecessary for models that fit entirely in VRAM.
            #
            # Step 1: Load model to CPU first
            # self.llm = Llama(
            #     model_path=model_path,
            #     n_ctx=Config.MODEL_N_CTX,
            #     n_gpu_layers=0,  # Force CPU-only loading initially
            #     verbose=False
            # )
            #
            # Step 2: Transfer model layers to GPU
            # This would require manual tensor manipulation if supported by llama-cpp-python,
            # but the library handles GPU offloading automatically via n_gpu_layers parameter.
            # Explicitly moving tensors after initialization is not supported in the current API.
            
            print(f"✅ Local LLM loaded successfully on {('GPU' if Config.MODEL_N_GPU_LAYERS != 0 else 'CPU')}")
            
        except Exception as e:
            raise RuntimeError(f"Critical error while loading the model: {e}")

    def _clean_gpu_memory(self):
        """Attempts to free GPU memory before loading the model."""
        print("🧹 Cleaning GPU memory...")
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                print("✨ PyTorch GPU cache cleared")
        except ImportError:
            pass
        except Exception as e:
            print(f"⚠️ Could not clear GPU cache: {e}")

    def generate(self, prompt: str) -> str:
        """
        Generates a response using the local model.
        """
        # Create a structured message for the LLM (Chat Format)
        # This is important because Instruct models expect a specific structure
        messages = [
            {"role": "system", "content": """You are a helpful and knowledgeable AI assistant. 

Your task is to provide clear, comprehensive, and accurate answers based on the provided context.

Guidelines:
1. Answer in the SAME LANGUAGE as the user's question
2. Use ONLY information from the provided context
3. Provide detailed explanations when appropriate
4. If the context doesn't contain enough information, acknowledge this
5. Structure your answer clearly with paragraphs if needed
6. Be precise and avoid circular definitions"""},
            {"role": "user", "content": prompt}
        ]

        print(f"Prompt sent to LLM: {messages}")

        try:
            output = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=800,  # Increased for more complete answers
                temperature=0.3,  # Slightly higher for better fluency
                stream=False
            )

            # Check if output is valid
            if not output or 'choices' not in output or not output['choices']:
                return "Error: No response from LLM"

            return output['choices'][0]['message']['content']
            
        except Exception as e:
            return f"Error generating response: {str(e)}"

    def stream(self, prompt: str):
        """
        Generates a streaming response using the local model.
        Yields tokens as they are generated for real-time display.
        """
        # Create a structured message for the LLM (Chat Format)
        messages = [
            {"role": "system", "content": """You are an expert assistant providing comprehensive answers based on document context.

Core Rules:
- CRITICAL: Always respond in the EXACT same language as the user's question
- Use ONLY the provided context
- Provide detailed, well-structured explanations
- Avoid circular definitions
- Include all relevant information from the context"""},
            {"role": "user", "content": prompt}
        ]

        try:
            # Stream the response token by token
            stream = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=1000,       # Increased for comprehensive answers
                temperature=0.4,       # Balanced between accuracy and fluency
                top_p=0.9,            # Nucleus sampling for better diversity
                repeat_penalty=1.1,   # Prevent repetition
                stream=True
            )

            # Yield each token as it's generated
            for chunk in stream:
                if chunk and 'choices' in chunk and chunk['choices']:
                    delta = chunk['choices'][0].get('delta', {})
                    if 'content' in delta:
                        yield delta['content']
                        
        except Exception as e:
            yield f"Error generating response: {str(e)}"