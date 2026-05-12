from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # llm配置
    LLM_MODEL: str
    LLM_PROVIDER: str
    LLM_BASE_URL: str
    LLM_API_KEY: str

    # 应用配置
    APP_TITLE: str
    APP_VERSION: str
    LOG_LEVEL: str

    # redis配置
    REDIS_URL: str
    REDIS_PASSWORD: str
    TOOL_CACHE_TTL: int = 93600  # 26个小时
    TOOL_CACHE_PREFIX: str = "MIYA:TOOL_CACHE:"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()