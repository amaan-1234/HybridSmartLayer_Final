"""
Pydantic Settings Management for Hybrid Smart Layer.

This module provides centralized configuration management using Pydantic Settings,
supporting environment variables and .env files.
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables and .env file.
    
    All settings can be overridden via environment variables with the same name.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # -------------------------------------------------------------------------
    # API Keys
    # -------------------------------------------------------------------------
    groq_api_key: str = Field(
        default="",
        description="Groq API key for LLM inference"
    )
    google_api_key: Optional[str] = Field(
        default=None,
        description="Google AI Studio API key (backup)"
    )
    
    # -------------------------------------------------------------------------
    # Model Configuration
    # -------------------------------------------------------------------------
    small_model: str = Field(
        default="llama-3.1-8b-instant",
        description="Small/fast model for simple queries"
    )
    large_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Large/smart model for complex queries"
    )
    
    # -------------------------------------------------------------------------
    # Cache Configuration
    # -------------------------------------------------------------------------
    cache_similarity_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for cache hit"
    )
    cache_db_path: Path = Field(
        default=Path("./data/cache_db"),
        description="Path to ChromaDB persistence directory"
    )
    memory_cache_size: int = Field(
        default=1000,
        ge=1,
        description="In-memory LRU cache size for exact query matches"
    )
    
    # -------------------------------------------------------------------------
    # Router Configuration
    # -------------------------------------------------------------------------
    router_complexity_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Complexity score threshold for large model routing"
    )
    router_uncertainty_low: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Lower bound of uncertainty zone"
    )
    router_uncertainty_high: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Upper bound of uncertainty zone"
    )
    router_model_path: Path = Field(
        default=Path("./models/calibrated_router"),
        description="Path to trained router model"
    )
    
    # -------------------------------------------------------------------------
    # Shadow Mode Configuration
    # -------------------------------------------------------------------------
    shadow_sample_rate: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Fraction of queries to shadow audit"
    )
    shadow_agreement_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Minimum similarity for agreement"
    )
    trust_score_initial: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Initial trust score"
    )
    trust_score_decay: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Trust score penalty per shadow mismatch"
    )
    trust_score_recovery: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Trust score recovery per successful audit"
    )
    trust_score_min: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Minimum trust score floor"
    )
    
    # -------------------------------------------------------------------------
    # Conversation Memory Configuration
    # -------------------------------------------------------------------------
    max_context_tokens: int = Field(
        default=4000,
        ge=100,
        description="Maximum tokens for conversation history context"
    )
    
    # -------------------------------------------------------------------------
    # API Server Configuration
    # -------------------------------------------------------------------------
    api_host: str = Field(
        default="0.0.0.0",
        description="API server host"
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="API server port"
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode"
    )
    
    # -------------------------------------------------------------------------
    # Training Configuration
    # -------------------------------------------------------------------------
    training_samples_per_dataset: int = Field(
        default=500,
        ge=1,
        description="Number of samples from each dataset"
    )
    training_batch_size: int = Field(
        default=16,
        ge=1,
        description="Training batch size"
    )
    training_epochs: int = Field(
        default=3,
        ge=1,
        description="Number of training epochs"
    )
    training_learning_rate: float = Field(
        default=2e-5,
        gt=0,
        description="Training learning rate"
    )
    
    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    log_level: str = Field(
        default="INFO",
        description="Logging level"
    )
    
    # -------------------------------------------------------------------------
    # Validators
    # -------------------------------------------------------------------------
    @field_validator("cache_db_path", "router_model_path", mode="before")
    @classmethod
    def convert_to_path(cls, v):
        """Convert string paths to Path objects."""
        if isinstance(v, str):
            return Path(v)
        return v
    
    @field_validator("log_level", mode="before")
    @classmethod
    def uppercase_log_level(cls, v):
        """Ensure log level is uppercase."""
        if isinstance(v, str):
            return v.upper()
        return v
    
    # -------------------------------------------------------------------------
    # Computed Properties
    # -------------------------------------------------------------------------
    @property
    def is_groq_configured(self) -> bool:
        """Check if Groq API is configured."""
        return bool(self.groq_api_key and self.groq_api_key != "your_groq_api_key_here")
    
    @property
    def is_google_configured(self) -> bool:
        """Check if Google AI is configured as backup."""
        return bool(self.google_api_key)
    
    @property
    def data_dir(self) -> Path:
        """Return the data directory path."""
        return Path("./data")
    
    @property
    def models_dir(self) -> Path:
        """Return the models directory path."""
        return Path("./models")
    
    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            self.data_dir / "raw",
            self.data_dir / "processed",
            self.cache_db_path,
            self.models_dir,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Uses LRU cache to ensure settings are only loaded once.
    Call get_settings.cache_clear() to reload settings.
    
    Returns:
        Settings: The application settings instance.
    """
    return Settings()


# Convenience function for quick access
settings = get_settings()
