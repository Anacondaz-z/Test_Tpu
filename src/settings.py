"""Application settings loaded from environment variables.

Central configuration for the LLM, embeddings, RAG, Qdrant and the
agent, read from the ``.env`` file via pydantic-settings.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class OpenAISettings(BaseSettings):
    """Settings for the OpenAI provider, loaded from the OPENAI_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="OPENAI_",
        env_file=".env",
        extra="ignore",
    )

    API_KEY: str


class LLMSettings(BaseSettings):
    """Settings for the chat model and the evaluation model."""

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        extra="ignore",
    )

    MODEL: str = "spoolnik/hermes-2-pro-mistral-7b:latest"
    TEMPERATURE: float = 0
    TIMEOUT: int = 100
    MAX_RETRIES: int = 2


class AgentSettings(BaseSettings):
    """Settings controlling the agent tool retry and call limits."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        extra="ignore",
    )

    TOOL_MAX_RETRIES: int = 2
    TOOL_CALL_LIMIT: int = 3


class Settings(BaseSettings):
    """Aggregates all nested settings groups into a single object."""

    llm: LLMSettings = LLMSettings()
    openai: OpenAISettings = OpenAISettings()
    agent: AgentSettings = AgentSettings()


settings = Settings()
