from dataclasses import dataclass
import os


@dataclass
class Config:
    # === LLM Backend Selection ===
    llm_backend: str = os.getenv("LLM_BACKEND", "openai")
    
    # === OpenAI Settings (Cloud) ===
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5.2")
    
    # === Local LLM Settings (llama-cpp-python) ===
    local_model_repo: str = os.getenv(
        "LOCAL_MODEL_REPO",
        "bartowski/Qwen2.5-72B-Instruct-GGUF"
    )
    local_model_file: str = os.getenv(
        "LOCAL_MODEL_FILE",
        "Qwen2.5-72B-Instruct-Q4_K_M.gguf"
    )
    local_context_length: int = 4096
    local_max_tokens: int = 1000
    local_threads: int = os.cpu_count() or 4
    local_gpu_layers: int = int(os.getenv("GPU_LAYERS", "0"))
    
    # === Embedding Model ===
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "nomic-ai/nomic-embed-text-v2-moe"
    )
    
    # === Chunking Settings ===
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # === Retrieval Settings ===
    top_k: int = 15
    similarity_threshold: float = 0.3
    
    # === Faithfulness Settings ===
    enable_nli_check: bool = True
    enable_claim_verification: bool = True
    confidence_threshold: float = 0.7
    max_claims_to_verify: int = 10
    
    # === Vector Store ===
    persist_directory: str = "./chroma_db"
    models_directory: str = "./models"
    
    @property
    def collection_name(self) -> str:
        return f"documents_{self.embedding_model.replace('/', '_').replace('-', '_')}"
    
    @property
    def is_local(self) -> bool:
        return self.llm_backend.lower() == "local"
    
    @property
    def uses_gpu(self) -> bool:
        """Check if GPU is configured (layers != 0)."""
        return self.local_gpu_layers != 0  # -1 or positive means GPU
    
    @property
    def llm_description(self) -> str:
        if self.is_local:
            if self.local_gpu_layers == 0:
                device = "CPU"
            elif self.local_gpu_layers == -1:
                device = "GPU (all layers)"
            else:
                device = f"GPU ({self.local_gpu_layers} layers)"
            return f"Local (llama-cpp: {self.local_model_file}, {device})"
        else:
            return f"Cloud (OpenAI: {self.openai_model})"


config = Config()


def set_backend(backend: str, model: str = None, gpu_layers: int = None):
    """Set the LLM backend."""
    global config
    config.llm_backend = backend.lower()
    
    if model:
        if config.is_local:
            config.local_model_file = model
        else:
            config.openai_model = model
    
    if gpu_layers is not None and config.is_local:
        config.local_gpu_layers = gpu_layers
    
    print(f"🔧 LLM Backend: {config.llm_description}")