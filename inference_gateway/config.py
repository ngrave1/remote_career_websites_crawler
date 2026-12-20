from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).parent.parent
ENV_PATH = BASE_DIR / ".env"

class InferenceConfig(BaseSettings):

    base_url: str = "http://localhost:8000/v1"
    model: str = "home-llm"

    concurrency: int = Field(default=2, ge=1)
    queue_timeout_s: float = Field(default=30, gt=0)
    request_timeout_s: float = Field(default=120, gt=0)
    max_tokens: int = Field(default=1024)
    timeout: int = Field(default=120)

    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_prefix="INFERENCE_",
        extra="ignore",
    )


config = InferenceConfig()