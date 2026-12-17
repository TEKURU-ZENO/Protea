import os
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic import ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    STARTUP_REQUIRE_DB: bool = False
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Database Settings overridden by Environment / .env
    POSTGRES_URL: str = (
        "postgresql://protea_user:dev_only_change_me@localhost:5432/protea"
    )
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "dev_only_change_me"
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minio_admin"
    MINIO_SECRET_KEY: str = "dev_only_change_me"
    MINIO_SECURE: bool = False

    model_config: ConfigDict = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        if not origins:
            return ["http://localhost:3000"]
        if self.ENVIRONMENT == "production" and "*" in origins:
            raise ValueError("Wildcard CORS origin '*' is prohibited in production.")
        return origins

    def validate_production_policy(self) -> None:
        if self.ENVIRONMENT != "production":
            return
        insecure = (
            "dev_only_change_me",
            "protea_secure_password",
            "neo4j_secure_password",
            "minio_secure_password",
            "",
        )
        if (
            any(tok in self.POSTGRES_URL for tok in insecure if tok)
            or self.NEO4J_PASSWORD in insecure
            or self.MINIO_SECRET_KEY in insecure
        ):
            raise RuntimeError(
                "Production startup blocked: default/placeholder database credentials must be replaced via environment variables."
            )


def load_yaml_config(env: str) -> Dict[str, Any]:
    root_dir = Path(__file__).resolve().parents[3]
    config_file = root_dir / "configs" / f"{env}.yaml"

    if not config_file.exists():
        config_file = Path("/app/configs") / f"{env}.yaml"
        if not config_file.exists():
            return {}

    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_settings() -> Settings:
    env = os.getenv("ENVIRONMENT", "development")
    yaml_data = load_yaml_config(env)

    db_config = yaml_data.get("database", {})
    pg_config = db_config.get("postgres", {})
    neo_config = db_config.get("neo4j", {})
    redis_config = db_config.get("redis", {})
    qdrant_config = db_config.get("qdrant", {})
    minio_config = db_config.get("minio", {})

    init_args = {
        "ENVIRONMENT": env,
        "DEBUG": yaml_data.get("debug", env != "production"),
        "STARTUP_REQUIRE_DB": yaml_data.get("startup_require_db", env == "production"),
        "CORS_ORIGINS": yaml_data.get(
            "cors_origins", "http://localhost:3000,http://127.0.0.1:3000"
        ),
        "POSTGRES_URL": pg_config.get(
            "url", "postgresql://protea_user:dev_only_change_me@localhost:5432/protea"
        ),
        "NEO4J_URI": neo_config.get("uri", "bolt://localhost:7687"),
        "NEO4J_USER": neo_config.get("user", "neo4j"),
        "NEO4J_PASSWORD": neo_config.get("password", "dev_only_change_me"),
        "REDIS_HOST": redis_config.get("host", "localhost"),
        "REDIS_PORT": redis_config.get("port", 6379),
        "QDRANT_HOST": qdrant_config.get("host", "localhost"),
        "QDRANT_PORT": qdrant_config.get("port", 6333),
        "MINIO_ENDPOINT": minio_config.get("endpoint", "localhost:9000"),
        "MINIO_ACCESS_KEY": minio_config.get("access_key", "minio_admin"),
        "MINIO_SECRET_KEY": minio_config.get("secret_key", "dev_only_change_me"),
        "MINIO_SECURE": minio_config.get("secure", False),
    }

    return Settings(**init_args)


settings = get_settings()
