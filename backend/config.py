"""
Configuration management for the application.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    database_url: str = "sqlite:///./product_discovery.db"

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_conversation_history: int = 10

    streamlit_port: int = 8501


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
