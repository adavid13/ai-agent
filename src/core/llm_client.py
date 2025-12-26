"""
Unified LLM client supporting:
- OpenAI API (cloud)
- llama-cpp-python (local, with optional CUDA support)
"""

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path

from config import config


class BaseLLMClient(ABC):
    """Base class for LLM clients."""
    
    @abstractmethod
    def generate(
        self, 
        prompt: str, 
        system: str = None, 
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> str:
        pass
    
    def generate_json(
        self, 
        prompt: str, 
        system: str = None,
        temperature: float = 0.0
    ) -> dict:
        json_prompt = prompt + "\n\nIMPORTANT: Respond with valid JSON only. No markdown, no explanation, just the JSON object."
        response = self.generate(json_prompt, system, temperature)
        return self._parse_json(response)
    
    def _parse_json(self, response: str) -> dict:
        response = response.strip()
        
        if "```" in response:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response)
            if match:
                response = match.group(1).strip()
        
        obj_start = response.find('{')
        arr_start = response.find('[')
        
        if obj_start == -1 and arr_start == -1:
            print(f"⚠️ No JSON found in response: {response[:200]}...")
            return {"error": "no_json_found", "raw": response[:500]}
        
        if obj_start != -1 and (arr_start == -1 or obj_start < arr_start):
            try:
                end = response.rfind('}')
                if end != -1 and end > obj_start:
                    return json.loads(response[obj_start:end+1])
            except json.JSONDecodeError:
                pass
        
        if arr_start != -1:
            try:
                end = response.rfind(']')
                if end != -1 and end > arr_start:
                    result = json.loads(response[arr_start:end+1])
                    if isinstance(result, list) and result and isinstance(result[0], dict):
                        return result[0]
                    return {"items": result}
            except json.JSONDecodeError:
                pass
        
        try:
            result = json.loads(response)
            if isinstance(result, list) and result and isinstance(result[0], dict):
                return result[0]
            return result if isinstance(result, dict) else {"value": result}
        except json.JSONDecodeError:
            print(f"⚠️ Could not parse JSON: {response[:200]}...")
            return {"error": "parse_failed", "raw": response[:500]}


class OpenAIClient(BaseLLMClient):
    """OpenAI API client."""
    
    def __init__(self):
        from openai import OpenAI
        
        if not config.openai_api_key:
            raise ValueError(
                "OpenAI API key not set. Either:\n"
                "  1. Set OPENAI_API_KEY environment variable\n"
                "  2. Use --local flag for local LLM"
            )
        
        self.client = OpenAI(api_key=config.openai_api_key)
        self.model = config.openai_model
        print(f"✓ Initialized OpenAI client (model: {self.model})")
    
    def generate(
        self, 
        prompt: str, 
        system: str = None, 
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            # max_tokens=max_tokens
        )
        return response.choices[0].message.content
    
    def generate_json(
        self, 
        prompt: str, 
        system: str = None,
        temperature: float = 0.0
    ) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)


class LlamaCppClient(BaseLLMClient):
    """llama-cpp-python client with optional CUDA support."""
    
    def __init__(self):
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python not installed.\n\n"
                "Install options:\n"
                "  CPU only:  pip install llama-cpp-python\n"
                "  With CUDA: CMAKE_ARGS=\"-DLLAMA_CUBLAS=on\" pip install llama-cpp-python --force-reinstall\n"
                "  Pre-built: pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121"
            )
        
        # Check if CUDA is available
        cuda_available = self._check_cuda_available()
        
        # Download model
        model_path = self._download_model()
        
        # Determine GPU layers
        gpu_layers = config.local_gpu_layers
        
        if gpu_layers != 0 and not cuda_available:
            print("⚠️ GPU layers requested but CUDA not available in llama-cpp-python!")
            print("   Falling back to CPU. To enable GPU:")
            print("   pip install llama-cpp-python --force-reinstall --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121")
            gpu_layers = 0
        
        # Display what we're doing
        if gpu_layers == 0:
            print("🖥️ Loading model on CPU...")
        elif gpu_layers == -1:
            print("🚀 Loading model on GPU (all layers)...")
        else:
            print(f"🚀 Loading model with {gpu_layers} layers on GPU...")
        
        self.llm = Llama(
            model_path=model_path,
            n_ctx=config.local_context_length,
            n_threads=config.local_threads,
            n_gpu_layers=gpu_layers,
            verbose=False
        )
        
        # Confirm what was actually loaded
        if gpu_layers != 0 and cuda_available:
            print(f"✓ Model loaded with GPU acceleration")
        else:
            print(f"✓ Model loaded on CPU")
    
    def _check_cuda_available(self) -> bool:
        """Check if CUDA is available in llama-cpp-python."""
        try:
            import llama_cpp
            
            # Method 1: Check for CUDA in the build info
            if hasattr(llama_cpp, 'llama_supports_gpu_offload'):
                return llama_cpp.llama_supports_gpu_offload()
            
            # Method 2: Try to check backend info
            if hasattr(llama_cpp, 'GGML_USE_CUDA') or hasattr(llama_cpp, 'GGML_USE_CUBLAS'):
                return True
            
            # Method 3: Try creating a small test (less reliable)
            try:
                # Check if llama_cpp was built with CUDA by inspecting the module
                import llama_cpp.llama_cpp as ll
                # If GGML_CUDA symbols exist, CUDA is available
                return hasattr(ll, 'ggml_cuda_compute_forward') or 'cuda' in str(dir(ll)).lower()
            except:
                pass
            
            # Method 4: Just try to detect CUDA via torch (if available)
            try:
                import torch
                return torch.cuda.is_available()
            except ImportError:
                pass
            
            # Fallback: Assume no CUDA
            return False
            
        except Exception as e:
            print(f"⚠️ Could not check CUDA availability: {e}")
            return False
    
    def _download_model(self) -> str:
        """Download model from HuggingFace if not cached."""
        from huggingface_hub import hf_hub_download
        
        print(f"📥 Model: {config.local_model_repo}/{config.local_model_file}")
        
        models_dir = Path(config.models_directory)
        models_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = hf_hub_download(
            repo_id=config.local_model_repo,
            filename=config.local_model_file,
            cache_dir=str(models_dir),
            resume_download=True
        )
        
        print(f"   Path: {model_path}")
        return model_path
    
    def generate(
        self, 
        prompt: str, 
        system: str = None, 
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> str:
        # Detect model type and use appropriate format
        model_file_lower = config.local_model_file.lower()
        
        if "llama-3" in model_file_lower or "llama3" in model_file_lower:
            # Llama 3 format
            if system:
                full_prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system}<|eot_id|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
            else:
                full_prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
            stop_tokens = ["<|eot_id|>", "<|end_of_text|>"]
            
        elif "qwen" in model_file_lower:
            # Qwen format
            if system:
                full_prompt = f"""<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
"""
            else:
                full_prompt = f"""<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
"""
            stop_tokens = ["<|im_end|>", "<|im_start|>"]
            
        elif "gemma" in model_file_lower:
            # Gemma format
            if system:
                full_prompt = f"""<start_of_turn>user
{system}

{prompt}<end_of_turn>
<start_of_turn>model
"""
            else:
                full_prompt = f"""<start_of_turn>user
{prompt}<end_of_turn>
<start_of_turn>model
"""
            stop_tokens = ["<end_of_turn>"]
            
        elif "phi" in model_file_lower:
            # Phi format
            if system:
                full_prompt = f"""<|system|>
{system}<|end|>
<|user|>
{prompt}<|end|>
<|assistant|>
"""
            else:
                full_prompt = f"""<|user|>
{prompt}<|end|>
<|assistant|>
"""
            stop_tokens = ["<|end|>", "<|user|>"]
            
        else:
            # Default Mistral format
            if system:
                full_prompt = f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{prompt} [/INST]"
            else:
                full_prompt = f"<s>[INST] {prompt} [/INST]"
            stop_tokens = ["</s>", "[INST]"]
        
        output = self.llm(
            full_prompt,
            # max_tokens=max_tokens,
            temperature=max(temperature, 0.01),
            stop=stop_tokens,
            echo=False
        )
        
        return output["choices"][0]["text"].strip()


class LLMClient:
    """Unified LLM client."""
    
    def __init__(self):
        if config.is_local:
            self._client = LlamaCppClient()
        else:
            self._client = OpenAIClient()
    
    def generate(
        self, 
        prompt: str, 
        system: str = None, 
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> str:
        return self._client.generate(prompt, system, temperature, max_tokens)
    
    def generate_json(
        self, 
        prompt: str, 
        system: str = None,
        temperature: float = 0.0
    ) -> dict:
        return self._client.generate_json(prompt, system, temperature)