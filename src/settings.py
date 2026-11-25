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

    MODEL: str = "gpt-5.4-nano"
    EVALUATION_MODEL: str = "gpt-5.4-mini"
    TEMPERATURE: float = 0
    TIMEOUT: int = 100
    MAX_RETRIES: int = 2


class EmbeddingSettings(BaseSettings):
    """Settings for the embedding model used in the vector store."""

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=".env",
        extra="ignore",
    )

    MODEL: str = "text-embedding-3-small"


class RagSettings(BaseSettings):
    """Settings for the retrieval pipeline: wiki access and chunking."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        extra="ignore",
    )

    COMPANY_URL: str
    BASE_URL: str
    WIKI_TOKEN: str

    RETRIEVER_K: int = 4
    CHUNK_SIZE: int = 300
    CHUNK_OVERLAP: int = 100


class QdrantSettings(BaseSettings):
    """Settings for the Qdrant database connection and collection."""

    model_config = SettingsConfigDict(
        env_prefix="QDRANT_",
        env_file=".env",
        extra="ignore",
    )

    HOST: str = "localhost"
    PORT: int = 6333
    URL: str
    COLLECTION_NAME: str

    VECTOR_SIZE: int = 1536
    DISTANCE: str = "COSINE"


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
    embedding: EmbeddingSettings = EmbeddingSettings()
    rag: RagSettings = RagSettings()
    qdrant: QdrantSettings = QdrantSettings()
    agent: AgentSettings = AgentSettings()


settings = Settings()
