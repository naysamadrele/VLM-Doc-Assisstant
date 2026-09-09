from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized app configuration, loaded from environment / .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # VLM provider
    vlm_provider: str = "anthropic"  # "anthropic" | "local_hf"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-5"
    local_vlm_model_id: str = "Qwen/Qwen2-VL-2B-Instruct"

    # Embeddings
    embedding_model: str = "clip-ViT-B-32"

    # Storage / retrieval
    data_dir: str = "./data/raw"
    index_dir: str = "./data/index"
    top_k: int = 4


settings = Settings()
