from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).parent.parent.parent.parent
ENV_PATH = BASE_DIR / ".env"

class AgentsConfig(BaseSettings):

    recursion_limit: int = Field(default=10, ge=2)
    investigation_timeout_s: float = Field(default=300, gt=0)
    
    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_prefix="AGENTS_",
        extra="ignore",
    )


config = AgentsConfig()
